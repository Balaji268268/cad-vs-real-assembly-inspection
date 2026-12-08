"""Dataset discovery, Red-channel stencil decoding, and boundary input validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import warnings

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class PartSpec:
    """One component entry from the CAD part-to-pixel JSON manifest."""

    name: str
    stencil_value: int
    node_id: int = 0


@dataclass(frozen=True)
class SampleCase:
    """Resolved input paths for a single CAD-vs-Real inspection run."""

    sample_id: str
    case_group: str
    real_path: Path
    cad_path: Path
    mask_path: Path
    json_path: Path


def imread_bgr(path: str | Path) -> np.ndarray:
    """Read an image safely across Unicode/Windows paths and return 3-channel BGR."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image file not found: {p}")
    buf = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image: {p}")
    return img


def read_stencil_mask(mask_path: str | Path) -> Tuple[np.ndarray, List[str]]:
    """Decode CAD stencil mask, automatically handling Red-channel BMPs and grayscale PNGs.

    Note: The supplied Mask_00_00.bmp files store StencilValue exclusively in the Red
    channel (G=0, B=0). Loading with cv2.IMREAD_GRAYSCALE corrupts IDs via 0.299*R
    luminance scaling, so we inspect channels explicitly via Pillow.
    """
    p = Path(mask_path)
    if not p.exists():
        raise FileNotFoundError(f"Mask file not found: {p}")
    notes: List[str] = []
    with Image.open(p) as im:
        arr = np.array(im)

    if arr.ndim == 2:
        return arr.astype(np.int32), notes

    if arr.ndim == 3 and arr.shape[2] >= 3:
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        if np.array_equal(r, g) and np.array_equal(r, b):
            return r.astype(np.int32), notes
        if int(g.max()) == 0 and int(b.max()) == 0:
            notes.append("Decoded stencil IDs from Red channel (G=0, B=0).")
            return r.astype(np.int32), notes
        # Check if one channel carries integer IDs while others are unused or constant
        if int(r.max()) > 0 and int(g.max()) <= 5 and int(b.max()) <= 5:
            notes.append("Decoded stencil IDs from primary Red channel.")
            return r.astype(np.int32), notes
        raise ValueError(
            f"Mask {p.name} contains color-coded RGB channels rather than discrete stencil IDs."
        )

    raise ValueError(f"Unsupported mask shape {arr.shape} in {p.name}")


def load_part_manifest(json_path: str | Path) -> Tuple[List[PartSpec], str, List[str]]:
    """Parse JSON manifest across both VizExperts schemas and simple dict schemas."""
    p = Path(json_path)
    if not p.exists():
        raise FileNotFoundError(f"JSON manifest not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        raw: Any = json.load(f)

    notes: List[str] = []
    key_name = p.name
    entries: List[Dict[str, Any]] = []

    if isinstance(raw, dict):
        # Schema A: {"Mask_00_00.bmp": [{"NodeId": 0, "Name": ..., "StencilValue": ...}]}
        first_val = next(iter(raw.values()), None)
        if isinstance(first_val, list):
            key_name = next(iter(raw.keys()))
            entries = first_val
        else:
            # Schema B: {"part_name": stencil_int}
            entries = [{"Name": str(k), "StencilValue": int(v)} for k, v in raw.items()]
    elif isinstance(raw, list):
        entries = raw
    else:
        raise ValueError(f"Unsupported JSON manifest structure in {p.name}")

    specs: List[PartSpec] = []
    seen_vals = set()
    for item in entries:
        sv = int(item["StencilValue"])
        name = str(item["Name"]).strip()
        if sv <= 0:
            raise ValueError(f"Invalid StencilValue {sv} for part '{name}' (0 is background).")
        if not name:
            raise ValueError(f"Empty part name for StencilValue {sv}.")
        if sv in seen_vals:
            raise ValueError(f"Duplicate StencilValue {sv} in {p.name}.")
        seen_vals.add(sv)
        specs.append(PartSpec(name=name, stencil_value=sv, node_id=int(item.get("NodeId", 0))))

    if not specs:
        raise ValueError(f"No parts found in {p.name}")
    return specs, key_name, notes


def validate_and_load_inputs(
    real_path: str | Path,
    cad_path: str | Path,
    mask_path: str | Path,
    json_path: str | Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[PartSpec], List[str]]:
    """Load and validate all 4 required inputs at the boundary."""
    real_bgr = imread_bgr(real_path)
    cad_bgr = imread_bgr(cad_path)
    mask, mask_notes = read_stencil_mask(mask_path)
    specs, json_key, json_notes = load_part_manifest(json_path)

    notes = mask_notes + json_notes
    if Path(mask_path).name != json_key and json_key != Path(json_path).name:
        notes.append(f"Manifest key '{json_key}' mapped to mask file '{Path(mask_path).name}'.")

    rh, rw = real_bgr.shape[:2]
    ch, cw = cad_bgr.shape[:2]
    mh, mw = mask.shape

    if (ch, cw) != (rh, rw):
        if abs((cw / ch) - (rw / rh)) > 0.02 * (rw / rh):
            msg = f"CAD size {cw}x{ch} differs in aspect ratio from Real {rw}x{rh}; letterboxed without stretching."
            warnings.warn(msg)
            notes.append(msg)
            scale_fit = min(rw / float(cw), rh / float(ch))
            nw = max(1, int(round(cw * scale_fit)))
            nh = max(1, int(round(ch * scale_fit)))
            cad_scaled = cv2.resize(cad_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
            cad_pad = np.zeros((rh, rw, 3), dtype=cad_bgr.dtype)
            ox, oy = (rw - nw) // 2, (rh - nh) // 2
            cad_pad[oy : oy + nh, ox : ox + nw] = cad_scaled
            cad_bgr = cad_pad
            if (mh, mw) != (rh, rw):
                m_scaled = cv2.resize(mask.astype(np.float32), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(np.int32)
                m_pad = np.zeros((rh, rw), dtype=np.int32)
                m_pad[oy : oy + nh, ox : ox + nw] = m_scaled
                mask = m_pad
                notes.append(f"Letterboxed stencil mask {mw}x{mh} -> {rw}x{rh} with nearest-neighbor.")
        else:
            cad_bgr = cv2.resize(cad_bgr, (rw, rh), interpolation=cv2.INTER_AREA)

    if mask.shape != (rh, rw):
        mask = cv2.resize(mask.astype(np.float32), (rw, rh), interpolation=cv2.INTER_NEAREST).astype(np.int32)
        notes.append(f"Resized stencil mask {mw}x{mh} -> {rw}x{rh} with nearest-neighbor.")

    manifest_ids = {s.stencil_value for s in specs}
    mask_ids = set(np.unique(mask).tolist()) - {0}
    if not (manifest_ids & mask_ids):
        raise ValueError("None of the JSON StencilValues appear anywhere in the mask.")

    return real_bgr, cad_bgr, mask, specs, notes


def _find_first(folder: Path, patterns: Tuple[str, ...]) -> Optional[Path]:
    for pat in patterns:
        hits = sorted(folder.glob(pat))
        if hits:
            return hits[0]
    return None


def discover_cases(data_root: str | Path) -> List[SampleCase]:
    """Discover all CAD-vs-Real cases under data_root supporting both prefix-paired prompt files and Drive folders."""
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"Data path not found: {root}")

    candidate_dirs = [root] + sorted([p for p in root.rglob("*") if p.is_dir()])
    cases: List[SampleCase] = []

    for d in candidate_dirs:
        group = d.name if d != root else root.name
        paired_reals = set()

        # 1. Match explicit per-sample prefix bundles: <prefix>_Real.* + <prefix>_CAD.* + <prefix>_Mask.* + <prefix>_PartNamesToPixelMap.json
        real_prompt_files = sorted(
            list(d.glob("*_Real.jpeg")) + list(d.glob("*_Real.jpg")) + list(d.glob("*_Real.png"))
        )
        for rp in real_prompt_files:
            prefix = rp.stem[:-5] if rp.stem.endswith("_Real") else rp.stem
            p_cad = _find_first(d, (f"{prefix}_CAD.png", f"{prefix}_CAD.jpg", f"{prefix}_CAD.jpeg"))
            p_mask = _find_first(d, (f"{prefix}_Mask.png", f"{prefix}_Mask.bmp"))
            p_json = _find_first(d, (f"{prefix}_PartNamesToPixelMap.json", f"{prefix}.json"))
            if p_cad and p_mask and p_json:
                paired_reals.add(rp)
                cases.append(
                    SampleCase(
                        sample_id=f"{group}__{rp.stem}",
                        case_group=group,
                        real_path=rp,
                        cad_path=p_cad,
                        mask_path=p_mask,
                        json_path=p_json,
                    )
                )

        # 2. Fall back to folder-level Drive / single-CAD naming for remaining real images
        cad = _find_first(d, ("FG_*.png", "*_CAD.png", "*_CAD.jpg", "*_CAD.jpeg"))
        mask = _find_first(d, ("Mask_*.bmp", "*_Mask.png", "*_Mask.bmp"))
        js = _find_first(d, ("*_PartNamesToPixelMap.json", "*.json"))
        if not (cad and mask and js):
            continue

        reals = sorted(
            list(d.glob("BG_*.png"))
            + list(d.glob("BG_*.jpg"))
            + list(d.glob("BG_*.jpeg"))
            + real_prompt_files
        )
        seen_real = set(paired_reals)
        for rp in reals:
            if rp in seen_real:
                continue
            seen_real.add(rp)
            cases.append(
                SampleCase(
                    sample_id=f"{group}__{rp.stem}",
                    case_group=group,
                    real_path=rp,
                    cad_path=cad,
                    mask_path=mask,
                    json_path=js,
                )
            )
    return cases
