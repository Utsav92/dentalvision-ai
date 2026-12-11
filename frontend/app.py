"""DentalVision AI research workstation (Streamlit, local only).

  .venv/bin/streamlit run frontend/app.py

Uploads stay in memory on this machine. A DICOM upload is written to a temporary
file for decoding and deleted immediately.
"""
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend import charting  # noqa: E402
from backend.detector import CLASS_NAMES, ENGINES, Detector  # noqa: E402
from backend.teeth import ToothSegmenter  # noqa: E402
from coreml.inference.run import draw  # noqa: E402
from preprocessing.image_io import clahe, load_gray, quality_report  # noqa: E402

DETECTOR_PT = ROOT / "checkpoints/DentalDetector.pt"
DETECTOR_ML = ROOT / "checkpoints/coreml/DentalDetector.mlpackage"
TEETH_PT = ROOT / "checkpoints/ToothSegmenter.pt"
TEETH_VAL = ROOT / "experiments/teeth/val.json"
UPLOAD_TYPES = ["png", "jpg", "jpeg", "tif", "tiff", "dcm", "dicom"]
NO_FINDINGS = ("No findings above the thresholds. This does NOT mean the teeth are healthy: "
               "the model misses many lesions and only looks for four categories.")


@st.cache_resource(show_spinner="Loading detector")
def load_detector(engine):
    return Detector(engine, DETECTOR_PT, DETECTOR_ML)


@st.cache_resource(show_spinner="Loading tooth model")
def load_teeth(mtime):
    return ToothSegmenter(TEETH_PT)


def read_upload(file):
    suffix = Path(file.name).suffix.lower()
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(file.getvalue())
        tmp.flush()
        return load_gray(tmp.name)


def analyse(gray, detector, thresholds):
    found = detector.predict(gray, conf=min(thresholds.values()))
    return [d for d in found if d["confidence"] >= thresholds[d["class"]]]


def png(bgr) -> bytes:
    return cv2.imencode(".png", bgr)[1].tobytes()


def read_json(path):
    path = ROOT / path
    return json.loads(path.read_text()) if path.exists() else None


def sidebar():
    st.sidebar.title("DentalVision AI")
    st.sidebar.caption("Research and education only. Not a medical device, not clinically validated.")
    page = st.sidebar.radio("View", ["Radiograph", "Batch", "Model evidence", "Limitations"])
    engine = st.sidebar.selectbox("Inference engine", ENGINES, index=ENGINES.index("coreml-all"),
                                  help="No fallback: if the selected engine fails, you see the error.")
    defaults = read_json("checkpoints/thresholds.json")
    st.sidebar.markdown("**Score thresholds** (defaults chosen on validation data)")
    thresholds = {c: st.sidebar.slider(c.replace("_", " "), 0.01, 0.95, float(defaults[c]), 0.01)
                  for c in CLASS_NAMES}
    return page, engine, thresholds


def run_requested(label, key, files) -> bool:
    """Always-visible run button. Results stay up across reruns until the files change."""
    ids = tuple(f.file_id for f in files)
    if st.button(label, type="primary", disabled=not ids, key=f"{key}_button"):
        st.session_state[key] = ids
    return bool(ids) and st.session_state.get(key) == ids


def radiograph_page(engine, thresholds):
    st.header("Panoramic radiograph")
    files = st.file_uploader("PNG, JPEG, TIFF or DICOM. Panoramic only.", type=UPLOAD_TYPES,
                             accept_multiple_files=True)
    file = files[0] if files else None
    if len(files) > 1:
        file = st.selectbox("Scan to view", files, format_func=lambda f: f.name)
    if not file:
        st.info("Upload a panoramic dental radiograph that you are authorised to use, then press Run.")
    if not run_requested("Run analysis", "single_run", [file] if file else []):
        return
    gray = read_upload(file)
    quality = quality_report(gray)
    if not 1.5 <= quality["aspect_ratio"] <= 3.2:
        st.warning(f"Aspect ratio {quality['aspect_ratio']:.2f} is unusual for a panoramic radiograph. "
                   "Other modalities (bitewing, periapical, CBCT, photographs) are not supported.")
    found = analyse(gray, load_detector(engine), thresholds)

    teeth = None
    if TEETH_PT.exists() and TEETH_VAL.exists():
        conf = json.loads(TEETH_VAL.read_text())["conf"]
        teeth = charting.unique_teeth(load_teeth(TEETH_PT.stat().st_mtime).predict(gray, conf))
        found = charting.assign_findings(found, teeth)

    enhance = st.toggle("Contrast enhancement (display only; the model sees the original)")
    shown = draw(clahe(gray) if enhance else gray, found)
    st.image(shown, channels="BGR", width="stretch")

    if teeth is None:
        st.caption("Dental chart unavailable: no evaluated tooth segmentation model yet.")
    else:
        st.subheader("Dental chart (FDI)")
        st.markdown(charting.odontogram_svg(charting.chart(teeth, found)), unsafe_allow_html=True)
        st.caption("Filled: model finding. Solid outline: tooth located, nothing reported (not confirmed "
                   "healthy). Dashed: not located (absent or missed).")
        for warning in charting.order_warnings(teeth):
            st.warning(f"Check numbering: {warning}")

    st.subheader("Model findings")
    if not found:
        st.warning(NO_FINDINGS)
    else:
        rows = []
        for d in found:
            row = {"finding": d["class"].replace("_", " "), "score (uncalibrated)": round(d["confidence"], 2)}
            if teeth is not None:
                row["FDI"] = "unassigned" if d["fdi"] is None else \
                    f"{d['fdi']}{' (ambiguous)' if d['fdi_ambiguous'] else ''}"
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Scores rank predictions; they are not probabilities of disease. Boxes surround the "
                   "whole affected tooth, not the lesion.")

    with st.expander("Image quality indicators (descriptive, not a validated quality check)"):
        st.json(quality)
    report = {"engine": engine, "thresholds": thresholds, "detections": found, "quality": quality,
              "note": NO_FINDINGS if not found else "Research model output; not a diagnosis."}
    a, b = st.columns(2)
    a.download_button("Annotated image", png(shown), "annotated.png", "image/png")
    b.download_button("Results (JSON)", json.dumps(report, indent=1), "results.json", "application/json")


def batch_page(engine, thresholds):
    st.header("Batch")
    files = st.file_uploader("Several panoramic radiographs", type=UPLOAD_TYPES, accept_multiple_files=True)
    if not files:
        st.info("Upload one or more panoramic radiographs, then press Run.")
    if not run_requested(f"Run {len(files)} image(s) on {engine}" if files else "Run batch", "batch_run", files):
        return
    detector = load_detector(engine)
    rows, failures, previews, buffer = [], [], [], io.BytesIO()
    bar = st.progress(0.0)
    with zipfile.ZipFile(buffer, "w") as z:
        for i, f in enumerate(files, 1):
            try:
                gray = read_upload(f)
                found = analyse(gray, detector, thresholds)
                shown = png(draw(gray, found))
                z.writestr(f"annotated/{i:03d}_{Path(f.name).stem}.png", shown)
                previews.append((f"{f.name}: {len(found)} finding(s)" if found else f"{f.name}: {NO_FINDINGS}", shown))
                rows += [{"file": f.name, "class": d["class"], "score": round(d["confidence"], 4),
                          **dict(zip(["x1", "y1", "x2", "y2"], d["box_xyxy"]))} for d in found]
            except Exception as e:  # report per file, keep going
                failures.append({"file": f.name, "error": repr(e)})
            bar.progress(i / len(files))
        table = pd.DataFrame(rows, columns=["file", "class", "score", "x1", "y1", "x2", "y2"])
        z.writestr("predictions.csv", table.to_csv(index=False))
        z.writestr("failures.csv", pd.DataFrame(failures, columns=["file", "error"]).to_csv(index=False))
    st.success(f"{len(files) - len(failures)} processed, {len(failures)} failed, {len(rows)} findings")
    st.dataframe(table, hide_index=True, width="stretch")
    if failures:
        st.dataframe(pd.DataFrame(failures), hide_index=True)
    st.download_button("Download all (zip)", buffer.getvalue(), "batch_results.zip", "application/zip",
                       on_click="ignore")
    for caption, image in previews:
        st.image(image, caption=caption, width="stretch")


def evidence_page():
    st.header("Model evidence")
    st.caption("Read from the experiment files on disk. Nothing here is typed in by hand.")
    splits = {"Validation": "experiments/eval/val.json", "Locked test": "experiments/eval/test.json",
              "DENTEX official test (translated labels)": "experiments/eval/official_test.json",
              "Core ML FP16, locked test": "experiments/eval/test_DentalDetector.json"}
    available = {k: read_json(v) for k, v in splits.items() if (ROOT / v).exists()}
    st.subheader("Detector")
    st.dataframe(pd.DataFrame([
        {"split": k, "radiographs": r["n_images"], "mAP50": r["overall"]["mAP50"],
         "95% CI": "{:.3f} to {:.3f}".format(*r["overall"]["mAP50_ci95"]),
         "mAP50-95": r["overall"]["mAP50_95"], "false positives / image": r["overall"]["fp_per_image"]}
        for k, r in available.items()]), hide_index=True, width="stretch")
    split = st.selectbox("Per-class detail", list(available))
    per_class = pd.DataFrame(available[split]["per_class"]).T
    st.dataframe(per_class[["AP50", "precision", "recall", "f1", "n_gt", "threshold"]].astype(float).round(3),
                 width="stretch")
    curves = available[split]["curves"]
    pr = pd.concat([pd.DataFrame({"recall": c["recall"], "precision": c["precision"], "class": n})
                    for n, c in curves.items() if c])
    st.line_chart(pr, x="recall", y="precision", color="class")

    bench = read_json("experiments/coreml/benchmark.json")
    if bench:
        st.subheader("Speed on this Mac")
        st.dataframe(pd.DataFrame(bench["results"])[["engine", "forward_p50_ms", "forward_p95_ms",
                                                     "end_to_end_p50_ms", "model_file_mb"]],
                     hide_index=True, width="stretch")
        st.caption("Measured while other jobs were running.")
    parity = read_json("experiments/coreml/parity.json")
    if parity:
        st.subheader("Core ML agreement with PyTorch CPU")
        st.dataframe(pd.DataFrame(parity)[["mlpackage", "engine", "images", "pytorch_detections",
                                           "coreml_detections", "matched",
                                           "images_with_identical_detection_set"]],
                     hide_index=True, width="stretch")
    teeth = {s: read_json(f"experiments/teeth/{s}.json") for s in ("val", "test")}
    if any(teeth.values()):
        st.subheader("Tooth segmentation and FDI numbering")
        st.json({s: r for s, r in teeth.items() if r})


def limitations_page():
    st.header("Intended use and limitations")
    st.markdown("""
- Research and education only. **Not clinically validated** and not approved by any regulator.
- Supports **panoramic radiographs** only.
- Looks for four categories: caries, deep caries, periapical lesion, impacted tooth. Everything else is
  invisible to it.
- Caries and periapical lesion performance is weak (see *Model evidence*).
- No finding does not mean a tooth is healthy.
- Gives no treatment, extraction, medication or procedure advice.
- Trained on DENTEX (CC BY-NC-SA 4.0, non-commercial). No external-site validation has been done.
""")


def main():
    st.set_page_config(page_title="DentalVision AI", layout="wide")
    page, engine, thresholds = sidebar()
    try:
        if page == "Radiograph":
            radiograph_page(engine, thresholds)
        elif page == "Batch":
            batch_page(engine, thresholds)
        elif page == "Model evidence":
            evidence_page()
        else:
            limitations_page()
    except FileNotFoundError as e:
        st.error(str(e))


main()
