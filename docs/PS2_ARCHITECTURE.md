# Problem Statement 2: Architecture for Location and Dimension Verification

## Why Part Presence Alone Cannot Catch Geometry Defects

Problem Statement 1 checks whether each CAD part exists in a single photograph. Simple alignment works there because a missing bolt leaves either flat painted metal or an open hole.

Checking whether parts sit at the exact location and match CAD dimensions is a physical metrology problem. Several limits prevent reliable single-photo millimeter checks:

1. No metric scale exists in an uncalibrated photo. Moving a camera 5% closer makes every bolt look 5% larger.
2. Small 3D tilt angles between the camera and the render (`FG_00.png`) cause protruding bolt heads to shift 10 to 35 px relative to recessed metal walls, even when tightened properly.
3. In `BG_00_TestImage2.png`, the top-right bolt and washer remain physically mounted on the panel, so a pure presence classifier passes them, yet the fastener pair is rotated and displaced off-axis.
4. A bolt backed out by 4 mm along its thread axis looks nearly identical in 2D contours to a seated bolt.

---

## System Architecture

```mermaid
flowchart TB
    subgraph INPUTS["1. Reference and Capture Inputs"]
        CAD["3D CAD Assembly (STEP / GLB) + GD&T Tolerances"]
        CAM["Calibrated RGB-D or Multi-View Camera (Intrinsics K, Distortion D)"]
    end

    subgraph REG["2. Cross-Domain Registration and 6-DoF Pose"]
        MATCH["LightGlue / Efficient LoFTR (CAD Renders <-> Real Frame)"]
        POSE["FoundationPose + PnP/RANSAC + Datum ICP -> Pose T_cam<-cad"]
        QUALITY["Capture Gate (Blur, Exposure, Reprojection Residual)"]
    end

    subgraph PROJ["3. Camera Re-Projection"]
        RENDER["Render Expected CAD Masks, Depth Buffer, and Primitives at T"]
        VIS["Visibility Gate (Mark Hidden Parts as CANNOT_JUDGE)"]
    end

    subgraph SEG["4. Physical Instance Localization"]
        PS1["PS1 Presence Gate (DINOv2 + Depth Relief + Edge Support)"]
        SAM["Prompted SAM 2 / FastSAM Segmentation + Sub-Pixel Edge Fit"]
    end

    subgraph METRO["5. Metric Measurement and Uncertainty Engine"]
        LOC["Location Deviation: dx, dy, dz (mm) and Rotation Error dTheta (deg)"]
        DIM["Dimension Fit: Circle/Hex/OBB in Metric Plane (M8 vs M10, OD/ID)"]
        UNC["Uncertainty Propagation (Pose Covariance + Pixel/Depth Noise)"]
        DEC["Decision: OK | MISPLACED | WRONG_SIZE | MISSING | CANNOT_JUDGE"]
    end

    subgraph OUT["6. Shop-Floor Outputs"]
        UI["Deviation Overlay + JSON/CSV QA Audit"]
        FEED["Operator Review Queue -> Active Learning Retrain"]
    end

    CAD --> MATCH
    CAM --> QUALITY --> MATCH --> POSE --> RENDER --> VIS
    CAD --> RENDER
    VIS --> PS1 --> SAM --> LOC
    SAM --> DIM
    LOC --> UNC
    DIM --> UNC
    UNC --> DEC --> UI --> FEED
```

---

## Stage-by-Stage Technical Breakdown

### Stage 1: Calibrated Inputs and Metric Scale
Replace static 2D PNG renders with a native 3D CAD assembly (`STEP` or `GLB`) carrying part parent-child relationships, datum planes, and engineering tolerances (such as `±0.5 mm` hole position limits and `13.0 mm` M8 vs `17.0 mm` M10 hex widths). Calibrate lens focal length and radial distortion `(K, D)` offline with a ChArUco target. At the inspection station, an RGB-D sensor or stereo rig maps each pixel directly to metric coordinates `(X, Y, Z)` in mm. If only a single RGB camera is available, anchor scale against a known panel dimension and extract relative relief with Depth Anything V2 (`arXiv:2406.09414`), leaving absolute depth checks as `CANNOT_JUDGE`.

### Stage 2: Cross-Domain 6-DoF Alignment
Standard SIFT fails across the appearance gap between flat CAD shading and shiny metal sitting on patterned cloth. Use LightGlue (`arXiv:2306.13643`) or Efficient LoFTR (`arXiv:2403.04765`) between pre-rendered CAD viewpoints and the live camera image, then estimate the rigid 6-DoF pose `T_cam<-cad = (R, t)` with FoundationPose (CVPR 2024) refined via Point-to-Plane ICP on structural panels (`Box`, `Side cover-1`). Never anchor pose estimation onto small bolts that might be missing or loose. If reprojection residuals exceed half the tightest tolerance, reject the capture before judging parts.

### Stage 3: Camera Re-Projection
Project the 3D CAD mesh into the solved viewpoint `T_cam<-cad` to generate a viewpoint-exact stencil mask, hole centers, expected edges, and surface normals. This removes the 10 to 35 px perspective offset seen earlier, and parts occluded behind front plates are explicitly marked `CANNOT_JUDGE`.

### Stage 4: Physical Segmentation and Primitive Fitting
Parts failing the Problem Statement 1 gate (`DINOv2` + `Depth Anything V2` + oriented edges) exit as `MISSING`. For present candidates, prompt SAM 2 (`arXiv:2408.00714`) or FastSAM (`arXiv:2306.12156`) with projected CAD boxes (`CNOS` style, `arXiv:2307.11067`) inside a `1.2x` search radius to locate shifted fasteners. Extract sub-pixel edge contours inside the physical plane and fit circles/ellipses for washers and bores, 6-sided hexagons for bolt widths and rotation angle, and oriented boxes for plates.

### Stage 5: Metric Tolerance and Uncertainty Guard
Transform fitted part centers and surface normals into the assembly datum frame to measure linear deviation `(dx, dy, dz)` in mm, angular rotation `dTheta` modulo bolt symmetry, and relative bolt-to-bolt pitch distances that cancel global pose jitter. Compare fitted diameters against the CAD hardware catalog to catch swapped sizes (such as M8 installed in an M10 slot). Propagate registration covariance and edge/depth repeatability noise following JCGM 106:2012 conformity rules: issue `OK` only inside tolerance minus uncertainty, `MISPLACED` or `WRONG_SIZE` when deviations clearly exceed uncertainty, and `CANNOT_JUDGE` whenever measurement uncertainty grows wider than the required tolerance.

---

## Working 2D/2.5D Prototype Included in Code

Since the supplied images lack camera calibration matrices `K`, millimeter specs, and 3D meshes, [src/placement_ps2.py](../src/placement_ps2.py) runs a single-photo 2D/2.5D prototype across coplanar hardware groups:
- Separates washer-mounted front fasteners from interior rear brackets so depth parallax does not cause false alerts.
- Predicts each fastener's expected shift from its coplanar siblings, rejecting affine overfitting when peer counts are small (`< 5`).
- Sweeps sharp gradient-crest contour scale (`0.72x..1.25x`) and DINOv2 sibling consistency to flag misplaced/rotated pairs (like `#10` and `#24` in `BG_00_TestImage2.png`) and wrong-size swaps while returning `CANNOT_JUDGE` when uncalibrated pose scatter exceeds 18%.

---

## References

1. DINOv2: M. Oquab et al., *"DINOv2: Learning Robust Visual Features without Supervision"*, arXiv:2304.07193 (2023).
2. CNOS: V. N. Nguyen et al., *"CNOS: A Strong Baseline for CAD-Based Novel Object Segmentation"*, ICCV 2023 Workshop (arXiv:2307.11067).
3. Depth Anything V2: L. Yang et al., *"Depth Anything V2"*, arXiv:2406.09414 (2024).
4. FastSAM: X. Zhao et al., *"Fast Segment Anything"*, arXiv:2306.12156 (2023).
5. SAM 2: N. Ravi et al., *"SAM 2: Segment Anything in Images and Videos"*, arXiv:2408.00714 (2024).
6. LightGlue: P. Lindenberger et al., *"LightGlue: Local Feature Matching at Light Speed"*, ICCV 2023 (arXiv:2306.13643).
7. LoFTR / Efficient LoFTR: J. Sun et al., CVPR 2021 (arXiv:2104.00680); Y. Wang et al., arXiv:2403.04765 (2024).
8. FoundationPose: B. Wen et al., *"FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects"*, CVPR 2024.
9. Conformity Assessment: BIPM / JCGM 106:2012, *"Evaluation of measurement data - The role of measurement uncertainty in conformity assessment"*.
