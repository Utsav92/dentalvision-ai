# Model card: DentalDetector (four-class pathology detector)

**Research prototype. Not clinically validated. Not for diagnosis or treatment decisions.**

## Model
YOLO11s (9.4 M parameters), COCO-pretrained, 960 px letterboxed input, panoramic radiographs only.
Classes: caries, deep_caries, periapical_lesion, impacted. Boxes enclose the whole abnormal tooth.

## Training
DENTEX, 526 radiographs (895 entries after train-only oversampling), AdamW, lr 0.001, cosine,
conservative augmentation (`configs/detector.yaml`). Stopped early at epoch 32; best epoch 12.
Epochs 1-8 used batch 8; the run was stopped by low system memory and resumed with batch 4.
Apple M5 Pro, 24 GB, MPS; roughly 2.5 min per epoch unloaded, up to 11 min while other jobs
caused swapping. MPS is not fully deterministic, so a rerun will not match exactly.

## Accuracy (thresholds chosen on validation only; 95% CI by resampling radiographs)
| Split | Radiographs | mAP50 | mAP50-95 | FP per image |
|---|---|---|---|---|
| Validation (also selected the checkpoint) | 96 | 0.568 (0.513-0.635) | 0.374 | 3.98 |
| **Internal test (locked)** | 101 | **0.513 (0.459-0.584)** | 0.328 (0.291-0.381) | 3.95 |
| Official test (caveated, see below) | 250 | 0.497 (0.461-0.541) | 0.317 | 3.65 |

Internal test, per class:
| Class | Boxes | AP50 | AP50-95 | Small-box AP50 | Precision | Recall | F1 | Threshold |
|---|---|---|---|---|---|---|---|---|
| impacted | 88 | 0.919 | 0.544 | 0.959 | 0.87 | 0.90 | 0.88 | 0.67 |
| deep_caries | 85 | 0.501 | 0.324 | 0.574 | 0.61 | 0.44 | 0.51 | 0.56 |
| caries | 331 | 0.404 | 0.286 | 0.318 | 0.34 | 0.57 | 0.43 | 0.12 |
| periapical_lesion | 24 | 0.227 | 0.157 | 0.232 | 0.56 | 0.21 | 0.30 | 0.21 |

Official test: literal translations of Turkish codes; deep_caries uses "kanal" (root canal) as an
unconfirmed proxy (AP50 0.337). Without it, mAP50 over the other three classes is 0.550.
"Small-box" means below the 33rd percentile of training box area; these are still whole-tooth boxes,
so it does not measure small-lesion detection.

## Core ML (101 internal test radiographs, compared with PyTorch CPU at confidence 0.25)
| Package | Size | Compute units | Detections (PyTorch 404) | Images identical | Max box shift (input px) | Test mAP50 |
|---|---|---|---|---|---|---|
| FP32 | 38.0 MB | ALL | 404 | 101/101 | <0.001 | not run |
| FP16 (default) | 19.1 MB | ALL | 404 | 101/101 | 0.54 | 0.513 |
| FP16 | 19.1 MB | CPU_ONLY | 403 | 98/101 | 2.12 | not run |
| 8-bit palette | 9.7 MB | ALL | 390 | 86/101 | 6.04 | 0.512 |

## Latency (FP16 package; 100 runs after warm-up; other training jobs were running)
| Engine | Forward p50 / p95 ms | End-to-end p50 / p95 ms | First inference ms | Load s | Peak RSS MB |
|---|---|---|---|---|---|
| PyTorch CPU | 303 / 542 | 286 / 348 | 362 | 0.16 | 778 |
| PyTorch MPS | 40 / 71 | 62 / 86 | 969 | 0.25 | 563 |
| Core ML CPU | 58 / 88 | 71 / 93 | 80 | 0.69 | 655 |
| Core ML CPU+GPU | 18 / 37 | 27 / 44 | 186 | 0.72 | 577 |
| Core ML CPU+NE | 11 / 14 | 18 / 20 | 26 | 1.72 | 619 |
| Core ML ALL | 19 / 38 | 27 / 44 | 159 | 0.59 | 644 |

Repeat on an idle machine before relying on these. Which operations actually ran on the Neural
Engine was not inspected.

## Known weaknesses
- Caries: about two of every three flagged boxes are false at the chosen threshold.
- Periapical lesion: finds about one in five on the internal test (only 24 boxes; wide uncertainty).
- Confidence scores are not calibrated.
- One dataset source; no external validation; no patient-level split possible.
- No rejection of non-dental, non-panoramic or poor-quality input.
