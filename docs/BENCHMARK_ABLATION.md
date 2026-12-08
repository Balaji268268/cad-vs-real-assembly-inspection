# Benchmark & Architecture Ablation Report

Generated automatically by `python benchmark.py` across three independent evaluation tracks.

## Track 1: Architecture Ablation on Supplied Real Photos (64 Visible Decisions)

| Configuration | Correct | Accuracy | Missing Caught | False Alarms | Score Margin (`min Pres - max Abs`) | Avg Time / Img |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Classical Geometry Only (--no-foundation) | 61/64 | 95.3% | 2/5 | 0 | `0.797 - 1.0` | 3.9s |
| Geometry + DINOv2 ViT-S/14 (no depth) | 63/64 | 98.4% | 5/5 | 1 | `0.314 - 0.418` | 5.73s |
| Full Hybrid AI (DINOv2 + Depth Anything V2 + Geo) | 64/64 | 100.0% | 5/5 | 0 | `0.597 - 0.368` | 7.31s |

## Track 2: Held-Out Real-Photo Degradation Suite (Fixed Thresholds)

Runs unchanged thresholds on `BG_00_TestImage`, `BG_00_TestImage3`, and `TestCase2/BG_00` (`36` visible parts, `5` missing per condition; `216` decisions total):

| Perturbation | Correct | Accuracy | Missing Caught | False Alarms | Confident Errors | Flagged `?` Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Gaussian Defocus Blur (sigma=1.6) | 36/36 | 100.0% | 5/5 | 0 | 0 | 0 |
| Horizontal Motion Blur (9 px) | 35/36 | 97.2% | 4/5 | 0 | 0 | 1 |
| Heavy JPEG Compression (Q=20) | 36/36 | 100.0% | 5/5 | 0 | 0 | 0 |
| Dim Low-Contrast Exposure (0.55x) | 36/36 | 100.0% | 5/5 | 0 | 0 | 0 |
| Diagonal Cross-Assembly Shadow | 36/36 | 100.0% | 5/5 | 0 | 0 | 0 |
| Camera +3 deg / 0.95x Scale / +38 px Shift | 36/36 | 100.0% | 5/5 | 0 | 0 | 0 |

## Track 3: Blind Synthetic Defect and PS2 Placement Suite (25 Scenes)

Summary across generated scenes (`25` runs total): `69/70` visible presence decisions matched ground truth, `4/5` moved bolts (+16 px / 25% shift) flagged, `5/5` wrong-size bolts (0.75x radius) flagged, `5/5` unlisted plate foreign objects caught, with `0` false PS2 alarms on clean plates.
