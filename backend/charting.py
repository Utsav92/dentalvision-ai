"""FDI charting: join tooth instances with pathology findings and draw an odontogram.

A tooth without a finding is NOT reported as healthy, and a tooth number without a
detection is NOT reported as missing: the models can fail in both cases.
"""
import numpy as np

QUADRANTS = (1, 2, 3, 4)
FDI = [q * 10 + t for q in QUADRANTS for t in range(1, 9)]
# Drawing order as seen on a panoramic radiograph (patient's right on the viewer's left).
UPPER = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28]
LOWER = [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38]

STATUS_TEXT = {
    "finding": "model finding (research output, needs review by a clinician)",
    "no_finding": "tooth located; no finding reported (not confirmed healthy)",
    "not_located": "tooth not located (may be absent or missed by the model)",
}
COLOURS = {"caries": "#f2c14e", "deep_caries": "#f07838", "periapical_lesion": "#e5484d",
           "impacted": "#a56eff"}


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def unique_teeth(teeth):
    """Keep the most confident instance per FDI number: {fdi: tooth}."""
    best = {}
    for t in sorted(teeth, key=lambda t: -t["confidence"]):
        best.setdefault(t["fdi"], t)
    return best


def assign_findings(findings, teeth, min_iou=0.3, margin=0.1):
    """Add 'fdi' (or None) and 'fdi_ambiguous' to a copy of each finding.

    Pathology boxes enclose the whole abnormal tooth, so box IoU is the match score.
    A match is ambiguous when a second tooth scores within `margin` of the best.
    """
    out = []
    for f in findings:
        scored = sorted(((box_iou(f["box_xyxy"], t["box_xyxy"]), n) for n, t in teeth.items()),
                        reverse=True)
        fdi, ambiguous = None, False
        if scored and scored[0][0] >= min_iou:
            fdi = scored[0][1]
            ambiguous = len(scored) > 1 and scored[0][0] - scored[1][0] < margin
        out.append({**f, "fdi": fdi, "fdi_ambiguous": ambiguous})
    return out


def order_warnings(teeth):
    """Tooth numbers whose left-to-right position contradicts dental anatomy."""
    warnings = []
    for row in (UPPER, LOWER):
        present = [n for n in row if n in teeth]
        x = [np.mean(teeth[n]["box_xyxy"][0::2]) for n in present]
        warnings += [f"teeth {present[i]} and {present[i + 1]} appear in reverse order"
                     for i in range(len(present) - 1) if x[i] > x[i + 1]]
    return warnings


def chart(teeth, findings):
    """32-entry dental chart from unique_teeth() output and assigned findings."""
    entries = {}
    for n in FDI:
        mine = [f for f in findings if f["fdi"] == n]
        status = "finding" if mine else "no_finding" if n in teeth else "not_located"
        entries[n] = {"fdi": n, "status": status, "findings": mine,
                      "tooth_confidence": teeth[n]["confidence"] if n in teeth else None}
    return entries


def odontogram_svg(entries, width=880) -> str:
    cell = width / 16
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 150" '
             f'width="100%" font-family="-apple-system, sans-serif">']
    for row, y in ((UPPER, 18), (LOWER, 80)):
        for i, n in enumerate(row):
            e = entries[n]
            x = i * cell + 3
            top = max(e["findings"], key=lambda f: f["confidence"], default=None)
            fill = COLOURS[top["class"]] if top else "#1c2833" if e["status"] == "no_finding" else "none"
            dash = ' stroke-dasharray="4 3"' if e["status"] == "not_located" else ""
            title = f"FDI {n}: " + (", ".join(f"{f['class']} {f['confidence']:.2f}" for f in e["findings"])
                                    or STATUS_TEXT[e["status"]])
            parts.append(
                f'<g><title>{title}</title><rect x="{x:.1f}" y="{y}" width="{cell - 6:.1f}" '
                f'height="48" rx="8" fill="{fill}" stroke="#5b7083"{dash}/>'
                f'<text x="{x + (cell - 6) / 2:.1f}" y="{y + 30}" text-anchor="middle" font-size="14" '
                f'fill="{"#0b0f14" if top else "#c9d6e2"}">{n}</text></g>')
    parts.append(f'<line x1="{width / 2}" y1="8" x2="{width / 2}" y2="138" stroke="#3a4a5a"/>'
                 f'<text x="4" y="146" font-size="11" fill="#8aa0b4">patient right</text>'
                 f'<text x="{width - 4}" y="146" text-anchor="end" font-size="11" fill="#8aa0b4">'
                 f'patient left</text></svg>')
    return "".join(parts)
