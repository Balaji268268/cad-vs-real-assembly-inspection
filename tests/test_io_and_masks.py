"""Unit tests for mask channel decoding, anti-aliasing cleanup, and manifest validation."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pytest

from src.config import InspectionConfig
from src.io_loader import discover_cases, load_part_manifest, read_stencil_mask, validate_and_load_inputs
from src.mask_processor import clean_and_extract_regions


def test_red_channel_bmp_does_not_corrupt_stencil_ids(tmp_path: Path):
    arr = np.zeros((100, 100, 3), dtype=np.uint8)
    arr[20:60, 20:60, 0] = 1  # StencilValue 1 in Red channel (G=0, B=0)
    arr[30:50, 30:50, 0] = 24
    mask_path = tmp_path / "Mask_00_00.bmp"
    Image.fromarray(arr).save(mask_path)

    decoded, notes = read_stencil_mask(mask_path)
    assert decoded[25, 25] == 1
    assert decoded[35, 35] == 24
    assert any("Red channel" in n for n in notes)


def test_color_coded_mask_raises_clear_error(tmp_path: Path):
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[:, :, 0] = 100
    arr[:, :, 1] = 200  # Distinct color channels, not stencil IDs
    arr[:, :, 2] = 50
    mask_path = tmp_path / "bad_mask.png"
    Image.fromarray(arr).save(mask_path)

    with pytest.raises(ValueError, match="color-coded"):
        read_stencil_mask(mask_path)


def test_manifest_handles_mismatched_key_and_rejects_zero_or_duplicates(tmp_path: Path):
    j_ok = tmp_path / "0000.json"
    j_ok.write_text(json.dumps({"0000_00.bmp": [{"NodeId": 0, "Name": "Box", "StencilValue": 32}]}))
    specs, key, _ = load_part_manifest(j_ok)
    assert key == "0000_00.bmp"
    assert specs[0].stencil_value == 32

    j_dup = tmp_path / "dup.json"
    j_dup.write_text(json.dumps({"m.bmp": [{"Name": "A", "StencilValue": 2}, {"Name": "B", "StencilValue": 2}]}))
    with pytest.raises(ValueError, match="Duplicate"):
        load_part_manifest(j_dup)

    j_zero = tmp_path / "zero.json"
    j_zero.write_text(json.dumps({"m.bmp": [{"Name": "Bg", "StencilValue": 0}]}))
    with pytest.raises(ValueError, match="Invalid StencilValue 0"):
        load_part_manifest(j_zero)


def test_anti_aliasing_slivers_filtered_as_not_visible():
    H, W = 500, 500
    mask = np.zeros((H, W), dtype=np.int32)
    mask[100:400, 100:400] = 2  # Real box
    mask[180:240, 180:240] = 10  # Real washer (3600 px)
    # 1-pixel anti-aliasing boundary slivers for occluded sv=1
    mask[100, 100:350] = 1
    mask[400, 100:350] = 1

    from src.io_loader import PartSpec
    specs = [PartSpec("side_cover", 1), PartSpec("box", 2), PartSpec("washer", 10)]
    cfg = InspectionConfig(min_cc_area_px=200)
    regs, _ = clean_and_extract_regions(mask, specs, (H, W), cfg)

    assert regs[1].visible_in_cad is False
    assert regs[2].visible_in_cad is True
    assert regs[10].visible_in_cad is True


def test_validate_supports_prompt_naming_and_rejects_empty_overlap(tmp_path: Path):
    cad = np.zeros((120, 120, 3), dtype=np.uint8)
    real = np.full((120, 120, 3), 128, dtype=np.uint8)
    mask = np.zeros((120, 120), dtype=np.uint8)
    mask[20:80, 20:80] = 5

    cv2.imwrite(str(tmp_path / "part1_CAD.png"), cad)
    cv2.imwrite(str(tmp_path / "part1_Real.jpeg"), real)
    cv2.imwrite(str(tmp_path / "part1_Mask.png"), mask)
    j = tmp_path / "part1_PartNamesToPixelMap.json"
    j.write_text(json.dumps({"part1_Mask.png": [{"Name": "plate", "StencilValue": 5}]}))

    r, c, m, specs, _ = validate_and_load_inputs(
        tmp_path / "part1_Real.jpeg",
        tmp_path / "part1_CAD.png",
        tmp_path / "part1_Mask.png",
        j,
    )
    assert r.shape == (120, 120, 3)
    assert m[40, 40] == 5
    assert specs[0].name == "plate"

    j_bad = tmp_path / "bad.json"
    j_bad.write_text(json.dumps({"part1_Mask.png": [{"Name": "missing", "StencilValue": 99}]}))
    with pytest.raises(ValueError, match="appear anywhere"):
        validate_and_load_inputs(
            tmp_path / "part1_Real.jpeg",
            tmp_path / "part1_CAD.png",
            tmp_path / "part1_Mask.png",
            j_bad,
        )


def test_discover_cases_pairs_multi_prefix_prompt_bundles(tmp_path: Path):
    for prefix, sv in (("Alpha", 2), ("Beta", 3)):
        cad = np.zeros((60, 60, 3), dtype=np.uint8)
        real = np.zeros((60, 60, 3), dtype=np.uint8)
        mask = np.zeros((60, 60), dtype=np.uint8)
        mask[10:40, 10:40] = sv
        cv2.imwrite(str(tmp_path / f"{prefix}_CAD.png"), cad)
        cv2.imwrite(str(tmp_path / f"{prefix}_Real.jpeg"), real)
        cv2.imwrite(str(tmp_path / f"{prefix}_Mask.png"), mask)
        (tmp_path / f"{prefix}_PartNamesToPixelMap.json").write_text(
            json.dumps({f"{prefix}_Mask.png": [{"Name": f"{prefix}_part", "StencilValue": sv}]})
        )

    cases = discover_cases(tmp_path)
    assert len(cases) == 2
    by_real = {c.real_path.name: c for c in cases}
    assert by_real["Alpha_Real.jpeg"].cad_path.name == "Alpha_CAD.png"
    assert by_real["Alpha_Real.jpeg"].mask_path.name == "Alpha_Mask.png"
    assert by_real["Beta_Real.jpeg"].cad_path.name == "Beta_CAD.png"
    assert by_real["Beta_Real.jpeg"].json_path.name == "Beta_PartNamesToPixelMap.json"


def test_validate_letterboxes_mismatched_aspect_without_stretching(tmp_path: Path):
    cad = np.zeros((100, 100, 3), dtype=np.uint8)
    real = np.full((100, 200, 3), 120, dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[25:75, 25:75] = 7

    cv2.imwrite(str(tmp_path / "sq_CAD.png"), cad)
    cv2.imwrite(str(tmp_path / "sq_Real.jpeg"), real)
    cv2.imwrite(str(tmp_path / "sq_Mask.png"), mask)
    j = tmp_path / "sq_PartNamesToPixelMap.json"
    j.write_text(json.dumps({"sq_Mask.png": [{"Name": "washer", "StencilValue": 7}]}))

    _, _, m, _, notes = validate_and_load_inputs(
        tmp_path / "sq_Real.jpeg",
        tmp_path / "sq_CAD.png",
        tmp_path / "sq_Mask.png",
        j,
    )
    assert m.shape == (100, 200)
    ys, xs = np.where(m == 7)
    w_box = int(xs.max() - xs.min() + 1)
    h_box = int(ys.max() - ys.min() + 1)
    assert abs(w_box - h_box) <= 1
    assert any("letterboxed" in n for n in notes)
