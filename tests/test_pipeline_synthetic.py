"""Synthetic assembly tests covering missing bolts, rotation, sizing, and unlisted objects."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.config import ABSENT, NOT_VISIBLE, PRESENT, PS2_MISPLACED, InspectionConfig
from src.pipeline import InspectionPipeline


def _build_synthetic_scene(root: Path, drop_bolt_4: bool = False, shift_px: tuple[int, int] = (0, 0)):
    H, W = 600, 800
    cad = np.zeros((H, W, 3), dtype=np.uint8)
    real = np.full((H, W, 3), 210, dtype=np.uint8)
    mask = np.zeros((H, W, 3), dtype=np.uint8)

    # Box plate
    cv2.rectangle(cad, (160, 100), (640, 500), (140, 90, 40), -1)
    cv2.rectangle(cad, (160, 100), (640, 500), (180, 120, 60), 3)
    cv2.rectangle(real, (160, 100), (640, 500), (120, 124, 128), -1)
    cv2.rectangle(real, (160, 100), (640, 500), (70, 72, 75), 4)
    cv2.rectangle(mask, (160, 100), (640, 500), (1, 0, 0), -1)

    bolts = [(260, 200, 2), (540, 200, 3), (260, 400, 4), (540, 400, 5)]
    for cx, cy, sv in bolts:
        # CAD bolt
        cv2.circle(cad, (cx, cy), 32, (30, 180, 210), -1)
        cv2.circle(cad, (cx, cy), 32, (20, 100, 130), 3)
        cv2.circle(mask, (cx, cy), 32, (sv, 0, 0), -1)

        if drop_bolt_4 and sv == 5:
            # Empty recessed hole instead of bolt
            cv2.circle(real, (cx, cy), 22, (115, 118, 120), -1)
            continue

        # Textured real bolt with metallic bevel & stamped groove
        cv2.circle(real, (cx, cy), 32, (175, 180, 185), -1)
        cv2.circle(real, (cx, cy), 32, (60, 62, 65), 3)
        pts = np.array([
            [cx + int(22 * np.cos(a)), cy + int(22 * np.sin(a))]
            for a in np.linspace(0, 2 * np.pi, 7)[:-1]
        ], dtype=np.int32)
        cv2.polylines(real, [pts], True, (235, 235, 235), 2)
        cv2.line(real, (cx - 10, cy - 4), (cx + 10, cy + 4), (50, 50, 50), 2)

    if shift_px != (0, 0):
        M = np.float32([[1, 0, shift_px[0]], [0, 1, shift_px[1]]])
        real = cv2.warpAffine(real, M, (W, H), borderValue=(210, 210, 210))

    cad_p = root / "sample_CAD.png"
    real_p = root / "sample_Real.jpeg"
    mask_p = root / "sample_Mask.png"
    json_p = root / "sample_PartNamesToPixelMap.json"

    cv2.imwrite(str(cad_p), cad)
    cv2.imwrite(str(real_p), real)
    Image.fromarray(mask).save(mask_p)
    json_p.write_text(json.dumps({
        "sample_Mask.png": [
            {"Name": "plate", "StencilValue": 1},
            {"Name": "bolt_1", "StencilValue": 2},
            {"Name": "bolt_2", "StencilValue": 3},
            {"Name": "bolt_3", "StencilValue": 4},
            {"Name": "bolt_4", "StencilValue": 5},
            {"Name": "rear_hidden_nut", "StencilValue": 6},
        ]
    }))
    return real_p, cad_p, mask_p, json_p


def test_synthetic_missing_bolt_and_global_shift(tmp_path: Path):
    # Geometry-only pass checks alignment, mask filtering, and bolt removal detection
    real_p, cad_p, mask_p, json_p = _build_synthetic_scene(tmp_path, drop_bolt_4=True, shift_px=(14, -10))
    cfg = InspectionConfig(use_foundation_models=False, presence_threshold=0.50)
    pipe = InspectionPipeline(cfg)
    rep, art = pipe.inspect_files(real_p, cad_p, mask_p, json_p, out_dir=tmp_path / "out")

    by_sv = {p.stencil_value: p for p in rep.parts}
    assert by_sv[1].status == PRESENT
    assert by_sv[2].status == PRESENT
    assert by_sv[3].status == PRESENT
    assert by_sv[4].status == PRESENT
    assert by_sv[5].status == ABSENT
    assert by_sv[6].status == NOT_VISIBLE
    assert Path(art["submission_panel"]).exists()


def test_synthetic_ps2_detects_moved_fastener(tmp_path: Path):
    real_p, cad_p, mask_p, json_p = _build_synthetic_scene(tmp_path, drop_bolt_4=False, shift_px=(0, 0))
    # Manually displace bolt_4 (sv=5 at 540,400) by +36px horizontally on the real plate
    real = cv2.imread(str(real_p))
    cv2.circle(real, (540, 400), 36, (120, 124, 128), -1)  # erase at nominal
    nx, ny = 576, 400
    cv2.circle(real, (nx, ny), 32, (175, 180, 185), -1)
    cv2.circle(real, (nx, ny), 32, (60, 62, 65), 3)
    pts = np.array([
        [nx + int(22 * np.cos(a)), ny + int(22 * np.sin(a))]
        for a in np.linspace(0, 2 * np.pi, 7)[:-1]
    ], dtype=np.int32)
    cv2.polylines(real, [pts], True, (235, 235, 235), 2)
    cv2.imwrite(str(real_p), real)

    cfg = InspectionConfig(use_foundation_models=False, local_shift_max_px=45, presence_threshold=0.45)
    pipe = InspectionPipeline(cfg)
    rep, _ = pipe.inspect_files(real_p, cad_p, mask_p, json_p)
    by_sv = {p.stencil_value: p for p in rep.parts}
    assert by_sv[5].status == PRESENT
    assert by_sv[5].ps2_status == PS2_MISPLACED


def test_synthetic_rotated_and_scaled_registration(tmp_path: Path):
    real_p, cad_p, mask_p, json_p = _build_synthetic_scene(tmp_path, drop_bolt_4=True, shift_px=(0, 0))
    real = cv2.imread(str(real_p))
    h, w = real.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 5.0, 0.94)
    M[0, 2] += 26.0
    M[1, 2] -= 18.0
    real_warped = cv2.warpAffine(real, M, (w, h), borderValue=(210, 210, 210))
    cv2.imwrite(str(real_p), real_warped)

    cfg = InspectionConfig(use_foundation_models=False, presence_threshold=0.45)
    pipe = InspectionPipeline(cfg)
    rep, _ = pipe.inspect_files(real_p, cad_p, mask_p, json_p)
    by_sv = {p.stencil_value: p for p in rep.parts}
    assert by_sv[1].status == PRESENT
    assert by_sv[2].status == PRESENT
    assert by_sv[3].status == PRESENT
    assert by_sv[4].status == PRESENT
    assert by_sv[5].status == ABSENT


def test_synthetic_ps2_detects_wrong_size_fastener(tmp_path: Path):
    real_p, cad_p, mask_p, json_p = _build_synthetic_scene(tmp_path, drop_bolt_4=False, shift_px=(0, 0))
    # Replace bolt_4 (radius 32) with an undersized bolt (radius 24 -> 0.75x) at nominal center
    real = cv2.imread(str(real_p))
    cv2.circle(real, (540, 400), 36, (120, 124, 128), -1)
    cv2.circle(real, (540, 400), 24, (175, 180, 185), -1)
    cv2.circle(real, (540, 400), 24, (60, 62, 65), 3)
    pts = np.array([
        [540 + int(16 * np.cos(a)), 400 + int(16 * np.sin(a))]
        for a in np.linspace(0, 2 * np.pi, 7)[:-1]
    ], dtype=np.int32)
    cv2.polylines(real, [pts], True, (235, 235, 235), 2)
    cv2.imwrite(str(real_p), real)

    cfg = InspectionConfig(use_foundation_models=False, presence_threshold=0.40)
    pipe = InspectionPipeline(cfg)
    rep, _ = pipe.inspect_files(real_p, cad_p, mask_p, json_p)
    by_sv = {p.stencil_value: p for p in rep.parts}
    assert by_sv[5].status == PRESENT
    assert by_sv[5].ps2_status == "WRONG_SIZE"


def test_synthetic_unlisted_foreign_object_flagged(tmp_path: Path):
    real_p, cad_p, mask_p, json_p = _build_synthetic_scene(tmp_path, drop_bolt_4=False, shift_px=(0, 0))
    real = cv2.imread(str(real_p))
    # Attach an extra foreign nut right in the open center of the flat plate (400, 300)
    cv2.circle(real, (400, 300), 24, (185, 190, 195), -1)
    cv2.circle(real, (400, 300), 24, (50, 52, 55), 3)
    cv2.circle(real, (400, 300), 10, (90, 92, 95), -1)
    cv2.imwrite(str(real_p), real)

    cfg = InspectionConfig(use_foundation_models=False, check_unlisted=True, presence_threshold=0.45)
    pipe = InspectionPipeline(cfg)
    rep, _ = pipe.inspect_files(real_p, cad_p, mask_p, json_p)
    assert len(rep.unlisted_anomalies) >= 1
    bx1, by1, bx2, by2 = rep.unlisted_anomalies[0]["bbox_xyxy"]
    assert bx1 <= 405 and bx2 >= 395 and by1 <= 305 and by2 >= 295
