# DentalVision AI

Local research prototype for finding dental abnormalities in **panoramic** radiographs
(Apple Silicon, PyTorch MPS, Core ML). **Not a medical device, not clinically validated, not
for diagnosis or treatment decisions.** A tooth with no detection is *not* shown to be healthy.

## Status
First detector trained: **mAP50 0.51** on a locked 101-radiograph internal test set. It is much better at
impacted teeth (AP50 0.92) than caries (0.40) or periapical lesions (0.23).
See `documentation/model_card_detector.md`.

Implemented: DENTEX download, validation and leakage-controlled splits; four-class YOLO11
detector training; evaluation; Core ML export, parity check, benchmark; command-line inference;
local Streamlit app (single and batch).

In progress: higher-resolution and tiling experiments, tooth segmentation and FDI numbering.
Not built yet: per-tooth classifier, explainability, uncertainty/calibration, quality classifier,
external validation. Only `DentalDetector` exists as a Core ML model.

## Demo
[demo/DentalVisionAI_demo.mp4](demo/DentalVisionAI_demo.mp4) (1.5 min). The 10 scans shown were
hand-picked from the test set as examples where the model does well; boxes are predictions, not
confirmed defects. Radiographs: DENTEX (Hamamci et al., arXiv:2305.19112), CC BY-NC-SA 4.0,
non-commercial use only.

Datasets and model weights are not in this repository.

## Commands (run from the project root)
```sh
sh scripts/setup.sh                                  # environment
P=.venv/bin/python
$P scripts/download_dentex.py                        # 6.7 GB, resumable, skips unlabelled pool
$P scripts/validate_dataset.py                       # manifests/ + documentation/dataset_report.md
$P scripts/prepare_yolo.py                           # partitions + YOLO labels + leakage audit
$P training/train_detector.py --name yolo11s_960     # add --resume to continue
$P evaluation/evaluate.py --split val  --weights checkpoints/DentalDetector.pt --out experiments/eval/val.json
$P evaluation/evaluate.py --split test --weights checkpoints/DentalDetector.pt \
   --thresholds-from experiments/eval/val.json --out experiments/eval/test.json
$P coreml/conversion/export.py --weights checkpoints/DentalDetector.pt
$P coreml/inference/verify.py --weights checkpoints/DentalDetector.pt \
   --mlpackage checkpoints/coreml/DentalDetector.mlpackage
$P coreml/benchmarks/benchmark.py --weights checkpoints/DentalDetector.pt \
   --mlpackage checkpoints/coreml/DentalDetector.mlpackage
$P coreml/inference/run.py <image-or-folder>         # Core ML inference / batch
$P -m pytest -q tests
```

## Things to know
- Boxes enclose the **whole abnormal tooth**, not the lesion boundary.
- The official DENTEX test labels are Turkish clinical codes with no documented mapping to the
  four classes. The primary test set is therefore an internal split of officially labelled
  radiographs; the official 250 are a secondary, caveated evaluation.
- No patient identifiers are published, so splitting is per radiograph.
- Many radiographs in the quadrant and enumeration subsets are byte-identical to validation and
  official-test images (`manifests/near_duplicates.csv`). Filter them before training on those subsets.

## Workstation app and tooth charting (added 2026-12-11)

```
.venv/bin/streamlit run frontend/app.py          # local only; prints its address
sh scripts/run_hires_training.sh                 # tooth segmentation + Phase 7 queue
.venv/bin/python evaluation/teeth.py --weights experiments/detector/yolo11s_seg_teeth/weights/best.pt \
    --split val --out experiments/teeth/val.json
```

The odontogram appears only after an evaluated tooth model is copied to
`checkpoints/ToothSegmenter.pt` and `experiments/teeth/val.json` exists.
Tooth segmentation is PyTorch (MPS) only; it has no Core ML export yet.

## License
The source code is licensed under [AGPL-3.0](LICENSE). This does not cover the radiographs shown
in the demo video, which come from DENTEX and remain CC BY-NC-SA 4.0 (non-commercial).
See `documentation/licensing.md`.
