#!/usr/bin/env python3
"""Resumable, selective DENTEX downloader.

Reads each remote zip's central directory with HTTP range requests and fetches
only the wanted members (by default: everything except the unlabelled pool),
verifying CRC32. Re-running skips files already present and correct.

DENTEX licence: CC BY-NC-SA 4.0 (non-commercial, share-alike).
"""
import argparse, concurrent.futures as cf, json, pathlib, struct, sys, threading, time, zlib

import requests

BASE = "https://huggingface.co/datasets/ibrahimhamamci/DENTEX/resolve/main/DENTEX/"
ARCHIVES = ["training_data.zip", "validation_data.zip", "test_data.zip"]
EXTRA = ["validation_triple.json"]
_local = threading.local()


def session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


def get_range(url, start, end, tries=6):
    """Bytes [start, end] inclusive, with retries."""
    for attempt in range(tries):
        try:
            r = session().get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
            if r.status_code == 206 and len(r.content) == end - start + 1:
                return r.content
            err = f"HTTP {r.status_code}, {len(r.content)} bytes"
        except requests.RequestException as e:
            err = repr(e)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"range request failed for {url}: {err}")


def central_directory(url):
    """Return [(name, method, crc, csize, usize, header_offset)] (zip64 aware)."""
    head = session().head(url, allow_redirects=True, timeout=120)
    size = int(head.headers["Content-Length"])
    tail = get_range(url, max(0, size - 70000), size - 1)
    i = tail.rfind(b"PK\x05\x06")
    count, cd_size, cd_off = struct.unpack("<HII", tail[i + 10:i + 20])
    j = tail.rfind(b"PK\x06\x06")
    if j >= 0:
        count, cd_size, cd_off = struct.unpack("<QQQ", tail[j + 32:j + 56])
    cd = get_range(url, cd_off, cd_off + cd_size - 1)
    out, p = [], 0
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        method = struct.unpack("<H", cd[p + 10:p + 12])[0]
        crc, csize, usize = struct.unpack("<III", cd[p + 16:p + 28])
        nlen, elen, clen = struct.unpack("<HHH", cd[p + 28:p + 34])
        off = struct.unpack("<I", cd[p + 42:p + 46])[0]
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra, q = cd[p + 46 + nlen:p + 46 + nlen + elen], 0
        while q + 4 <= len(extra):
            tag, ln = struct.unpack("<HH", extra[q:q + 4])
            if tag == 1:
                vals, k = extra[q + 4:q + 4 + ln], 0
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
                if off == 0xFFFFFFFF:
                    off = struct.unpack("<Q", vals[k:k + 8])[0]
            q += 4 + ln
        out.append((name, method, crc, csize, usize, off))
        p += 46 + nlen + elen + clen
    return out


def fetch_member(url, entry, root):
    name, method, crc, csize, usize, off = entry
    dest = (root / name).resolve()
    if not dest.is_relative_to(root.resolve()):
        raise RuntimeError(f"unsafe path in archive: {name}")
    if dest.exists() and dest.stat().st_size == usize and zlib.crc32(dest.read_bytes()) == crc:
        return 0
    hdr = get_range(url, off, off + 29)
    nlen, elen = struct.unpack("<HH", hdr[26:30])
    start = off + 30 + nlen + elen
    raw = get_range(url, start, start + csize - 1) if csize else b""
    data = zlib.decompress(raw, -15) if method == 8 else raw
    if zlib.crc32(data) != crc:
        raise RuntimeError(f"CRC mismatch: {name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return csize


def wanted(name, include_unlabelled):
    if name.endswith("/") or "__MACOSX" in name or name.endswith(".DS_Store"):
        return False
    return include_unlabelled or "unlabelled" not in name.lower()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="datasets/raw/dentex")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--include-unlabelled", action="store_true")
    ap.add_argument("--list-only", action="store_true")
    a = ap.parse_args()
    root = pathlib.Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    jobs, inventory = [], {}
    for arc in ARCHIVES:
        url = BASE + arc
        entries = central_directory(url)
        folders = {}
        for e in entries:
            if e[0].endswith("/"):
                continue
            k = e[0].rsplit("/", 1)[0]
            n, s = folders.get(k, (0, 0))
            folders[k] = (n + 1, s + e[3])
        inventory[arc] = folders
        print(arc, flush=True)
        for k, (n, s) in sorted(folders.items()):
            print(f"   {k}: {n} files, {s / 1e9:.3f} GB", flush=True)
        jobs += [(url, e, root / arc.removesuffix(".zip")) for e in entries
                 if wanted(e[0], a.include_unlabelled)]
    (root / "inventory.json").write_text(json.dumps(inventory, indent=1))
    # Fetch what the pathology detector needs first.
    jobs.sort(key=lambda j: 0 if ("disease" in j[1][0]) else 1)
    total = sum(j[1][3] for j in jobs)
    print(f"selected {len(jobs)} files, {total / 1e9:.2f} GB", flush=True)
    if a.list_only:
        return
    for f in EXTRA:
        (root / f).write_bytes(session().get(BASE + f, timeout=120).content)
    done, got, failed, t0 = 0, 0, [], time.time()
    with cf.ThreadPoolExecutor(a.workers) as pool:
        futs = {pool.submit(fetch_member, *j): j[1][0] for j in jobs}
        for fut in cf.as_completed(futs):
            done += 1
            try:
                got += fut.result()
            except Exception as e:  # report and continue; re-run to resume
                failed.append((futs[fut], str(e)))
            if done % 100 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} files, {got / 1e9:.2f} GB fetched, "
                      f"{got / 1e6 / (time.time() - t0):.1f} MB/s", flush=True)
    if failed:
        print("FAILED:", len(failed), failed[:5])
        sys.exit(1)
    print("download complete", flush=True)


if __name__ == "__main__":
    main()
