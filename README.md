# CAD vs Real Assembly Part Inspection

**Candidate:** Venkata Balaji Ananthagari | `venkatabalaji529@gmail.com` | https://github.com/Balaji268268

Submission for the VizExperts AI Developer Intern assignment. The project checks physical assembly photos against a CAD render, stencil mask, and JSON part table (Problem Statement 1), paired with a 6-DoF location and dimension verification design plus a 2D/2.5D prototype (Problem Statement 2).

## Findings from Inspecting the Dataset

Looking closely at the pixels and JSON files in `AI_sample_CAD` turned up four traps that break basic pixel-diff or grayscale scripts:

1. `Mask_00_00.bmp` stores part IDs only inside its Red channel while Green and Blue stay at zero. Loading the image with standard OpenCV grayscale weights (`0.299 * R`) corrupts every ID before inspection even starts. [src/io_loader.py](src/io_loader.py) reads channels with Pillow and extracts raw Red channel IDs directly.
2. `TestCase2/0000.json` uses `"0000_00.bmp"` as its JSON root key even though the image files are named `FG_00.png` and `Mask_00_00.bmp`. The parser reads the inner part array regardless of the root label.
3. Out of 32 listed components per assembly, most sit behind opaque metal plates in the camera view. Renderer anti-aliasing leaves 1-pixel border lines matching occluded IDs. A `3x3` morphological opening and connected-component area cutoff (`>= 250 px`) isolates the 14 observable parts in TestCase1 and 8 observable parts in TestCase2 while marking hidden parts `NOT_VISIBLE`.
4. Physical photos sit tilted slightly relative to `FG_00.png`, shifting bolts by 10 to 35 px against flat painted walls. Glare, metal reflections, and a patterned cloth background cause standard SIFT keypoint matching to fail.

## How Problem Statement 1 Works

Each input pair runs through coarse silhouette chamfer alignment (`src/registration.py`) followed by local boundary refinement (`src/features_geometry.py`). Bolts seated inside washers search tightly (`±6` working px) around their matched washer offset in [src/detector.py](src/detector.py) so a missing bolt head cannot latch onto the washer rim underneath it. Boundary hardware sticking past the box edge is compared only against other boundary hardware.

Presence scoring combines three signals (`src/features_foundation.py`, `src/features_geometry.py`):
1. DINOv2 (`facebook/dinov2-small`) computes masked patch-token cosine similarity between CAD and photo crops, checking 90-degree rotations and orderless patch bags so rotated bolt heads match while painted blank patches or marker scribbles fail. Content-hashed caching skips recomputing identical CAD patches across batch images.
2. Depth Anything V2 (`depth-anything/Depth-Anything-V2-Small-hf`) estimates local surface height relief (`+dz`) relative to each part's support ring, separating raised bolts (`+0.27` on `TestCase2`) from recessed empty holes (`-0.08`) and scribbled patches (`-0.07`).
3. Oriented gradient edges and detail SNR verify sharp physical borders and reject smooth empty bores where both boundary support and interior texture stay near the body-paint noise floor.

The detector also measures worst-axis image blur (`blur_sigma_px`) to compute effective sampling error (`score_se`), appends `?` to borderline tags on overlays, and scans flat panel interiors away from known hardware to flag unlisted physical objects (`UNLISTED #1 ?` picks up the extra inner-wall bolt in `AI_sample_CAD`).

## Accuracy on Supplied Photos

Running `python evaluate.py` gives **64/64 (100.0%)** visible part decisions correct across all 5 images (`5/5` missing caught, `0` false alarms, `7.31s` average per 12 MP image on CPU):

| Sample | Visible | Correct | Expected Missing | Predicted Missing | PS2 Location / Size | Unlisted | Wrong Alarms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AI_sample_CAD__BG_00` | 14 | 14 / 14 | None | None | 5 OK | 1 (`#1` inner nut) | 0 |
| `AI_sample_CAD__BG_00_TestImage` | 14 | 14 / 14 | `#10`, `#24` | `#10`, `#24` | 4 OK | 1 (`#1` inner nut) | 0 |
| `AI_sample_CAD__BG_00_TestImage2` | 14 | 14 / 14 | None | None | `#10`, `#24` `MISPLACED` | 1 (`#1` inner nut) | 0 |
| `AI_sample_CAD__BG_00_TestImage3` | 14 | 14 / 14 | `#25` | `#25` | 5 OK | 1 (`#1` inner nut) | 0 |
| `TestCase2__BG_00` | 8 | 8 / 8 | `#30`, `#31` | `#30`, `#31` | Unpaired fasteners | 0 | 0 |

All 5 absent components scored between `0.01` and `0.37`; all 59 present components scored between `0.60` and `1.00` against the `0.52` decision cutoff. On `BG_00_TestImage2.png`, Problem Statement 2 flags `#10 large_washer_1` (`17.8 px`, `0.92x`) and `#24 hex nut` (`45.1 px`) in amber (`MISPLACED`) with side-by-side close-up evidence. Across `AI_sample_CAD`, the real metal box mounts an extra inner-wall lock nut inside the upper-left wall (`[1411, 496, 1565, 627]`) that is absent from `FG_00.png` and `Mask_00_00.bmp`, so panels flag it in violet (`UNLISTED #1 ?`) for BOM review.

### Sample Visual Outputs

Problem Statement 1 missing part detection (`TestImage3`: `#25` missing nut caught, `#1` inner lock nut flagged as `UNLISTED`):

![PS1 Missing Part Detection](docs/preview_ps1_missing.jpg)

Problem Statement 2 displaced fastener detection (`TestImage2`: `#10` and `#24` flagged `MISPLACED` with close-up evidence):

![PS2 Displaced Fastener Detection](docs/preview_ps2_misplaced.jpg)

## Ablation, Degradation Stress & Automated Tests

Full quantitative tables are saved in [docs/BENCHMARK_ABLATION.md](docs/BENCHMARK_ABLATION.md) (`python benchmark.py`):
- Ablation (64 real checks): geometry alone scores 61/64 (`2/5` missing); adding DINOv2 reaches 63/64 (`5/5` missing, `1` false alarm); adding Depth Anything V2 reaches 64/64 (`5/5` missing, `0` false alarms).
- Held-out degradation suite (216 unseen checks across blur, 9 px motion blur, JPEG Q=20, dim 0.55x exposure, shadow band, and +3 deg tilt/scale/shift): `215/216 (99.5%)` accurate, `29/30` missing caught, `0` false alarms, and `0` confident errors (the lone motion-blur miss triggered the `?` low-confidence warning).
- Blind synthetic scenes (25 unseen runs): `69/70` presence accuracy, `4/5` moved bolts caught, `5/5` wrong-size bolts caught (`0.75x`), `5/5` unlisted panel objects caught, `0` false PS2 flags on clean plates.
- Test suite (`python -m pytest -v`): all `15/15` unit, loader, letterboxing, rotation, PS2, unlisted object, and FastAPI contract checks pass (also configured in [.github/workflows/ci.yml](.github/workflows/ci.yml)).

## Problem Statement 2 Summary

Full system notes and diagrams live in [docs/PS2_ARCHITECTURE.md](docs/PS2_ARCHITECTURE.md) and [docs/ps2_architecture_diagram.png](docs/ps2_architecture_diagram.png). The proposed shop-floor pipeline pairs 3D `STEP`/`GLB` tolerances and calibrated RGB-D cameras with LightGlue + FoundationPose 6-DoF alignment, viewpoint re-projection, prompted SAM 2 fitting, and JCGM 106 uncertainty guards (`OK`, `MISPLACED`, `WRONG_SIZE`, `MISSING`, `CANNOT_JUDGE`). Our working 2D/2.5D prototype in [src/placement_ps2.py](src/placement_ps2.py) handles coplanar perspective drift and size checks without inventing uncalibrated millimeter figures.

![Problem Statement 2 Architecture](docs/ps2_architecture_diagram.png)

## Usage

Install dependencies (`torch`, `transformers`, `opencv-python`, `fastapi`, `reportlab`, `pytest`):

```powershell
pip install -r requirements.txt
```

> Raw assignment photos and 8-bit BMP stencils (`~107 MB`) are excluded from Git via `.gitignore`. Place the assignment `AI_sample_CAD/` folder under `data/` before running batch evaluation.

Run evaluation against `data/ground_truth.json`, rebuild the PDF pack, run the stress benchmark, or run automated tests:

```powershell
python evaluate.py
python build_pdf.py
python benchmark.py
python -m pytest -v
```

Run on four explicit input files (`*_Real`, `*_CAD`, `*_Mask`, `*_PartNamesToPixelMap.json`):

```powershell
python inspect_parts.py `
  --real data/AI_sample_CAD/BG_00_TestImage.png `
  --cad data/AI_sample_CAD/FG_00.png `
  --mask data/AI_sample_CAD/Mask_00_00.bmp `
  --json data/AI_sample_CAD/0000.json `
  --out output
```

Pass `--no-foundation` to run geometry-only CPU mode without Hugging Face models.

Start the FastAPI web interface and open `http://127.0.0.1:8000` to inspect cases, upload new 4-file sets, check per-part AI metrics, download JSON/CSV outputs, and view the Problem Statement 2 diagram:

```powershell
uvicorn app:app --host 127.0.0.1 --port 8000
```

## Project Layout

```text
app.py                              FastAPI backend and static studio mount
inspect_parts.py                    CLI runner for folder batch or 4-file inspection
evaluate.py                         Checks pipeline accuracy against ground_truth.json
benchmark.py                        3-track ablation, degradation stress and synthetic PS2 runner
build_pdf.py                        Compiles two-column technical report PDF (<1 MB)
candidate_meta.json                 Candidate header fields for PDF report
frontend/                           Browser UI (HTML, CSS, vanilla JS)
src/
  config.py                         Parameters and typed report dataclasses
  io_loader.py                      Prefix pairing, aspect letterboxing and Red-channel reading
  mask_processor.py                 Morphology filter, visibility gate and part hierarchy
  registration.py                   Global CAD silhouette alignment
  features_foundation.py            Cached DINOv2 ViT-S/14 and Depth Anything V2 inference
  features_geometry.py              Oriented edge fit, blur estimate and sharp PS2 scale check
  detector.py                       Score fusion, sampling SE, unlisted object check and verdicts
  placement_ps2.py                  Coplanar 2D/2.5D shift and scale deviation prototype
  visualizer.py                     Two-pass overlay drawing, ? tags and close-up strips
  reporter.py                       Per-part JSON, CSV and HTML gallery writers
  pipeline.py                       Inspection coordinator
docs/
  BENCHMARK_ABLATION.md             Ablation, degradation stress and synthetic PS2 results
  PS2_ARCHITECTURE.md               Problem Statement 2 design and JCGM 106 uncertainty spec
  render_architecture_diagram.py    Renders docs/ps2_architecture_diagram.png
  ps2_architecture_diagram.png      6-stage PS2 workflow diagram
  preview_ps1_missing.jpg           Sample PS1 panel output preview
  preview_ps2_misplaced.jpg         Sample PS2 panel output preview
tests/
  test_io_and_masks.py              Mask channel, multi-prefix loader, letterboxing and visibility tests
  test_pipeline_synthetic.py        Synthetic removal, rotation, PS2 move/size and unlisted tests
  test_api.py                       FastAPI contract, upload rejection and path safety tests
.github/workflows/ci.yml            Automated pytest GitHub Actions workflow
```

## References

1. DINOv2: M. Oquab et al., *"DINOv2: Learning Robust Visual Features without Supervision"*, arXiv:2304.07193 (2023).
2. Depth Anything V2: L. Yang et al., *"Depth Anything V2"*, arXiv:2406.09414 (2024).
3. CNOS: V. N. Nguyen et al., *"CNOS: A Strong Baseline for CAD-Based Novel Object Segmentation"*, ICCV 2023 Workshop, arXiv:2307.11067.
4. FastSAM: X. Zhao et al., *"Fast Segment Anything"*, arXiv:2306.12156 (2023).
5. SAM 2: N. Ravi et al., *"SAM 2: Segment Anything in Images and Videos"*, arXiv:2408.00714 (2024).
6. LightGlue: P. Lindenberger, P.-E. Sarlin, M. Pollefeys, *"LightGlue: Local Feature Matching at Light Speed"*, ICCV 2023, arXiv:2306.13643.
7. LoFTR and Efficient LoFTR: J. Sun et al., CVPR 2021, arXiv:2104.00680; Y. Wang et al., arXiv:2403.04765 (2024).
8. FoundationPose: B. Wen et al., *"FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects"*, CVPR 2024.
9. Conformity Assessment: BIPM / JCGM 106:2012, *"Evaluation of measurement data - The role of measurement uncertainty in conformity assessment"*.
