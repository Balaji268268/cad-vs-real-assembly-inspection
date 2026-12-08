"""DINOv2 ViT-S/14 patch similarity and Depth Anything V2 relative height signals.

Papers referenced:
- Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision", arXiv:2304.07193 (2023).
- Yang et al., "Depth Anything V2", arXiv:2406.09414 (2024).
- Nguyen et al., "CNOS: A Strong Baseline for CAD-Based Novel Object Segmentation", ICCV 2023 Workshop (arXiv:2307.11067).
"""

from __future__ import annotations

import hashlib
import os
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

# Suppress unnecessary TensorFlow startup logs when transformers loads PyTorch vision models
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel, AutoModelForDepthEstimation

from .config import InspectionConfig


def _load_hf_model(loader_cls, model_id: str):
    try:
        return loader_cls.from_pretrained(model_id, local_files_only=True)
    except Exception:
        return loader_cls.from_pretrained(model_id)


class FoundationModelBundle:
    """Lazy-loaded, reusable CPU/GPU inference engine for DINOv2 and Depth Anything V2."""

    def __init__(self, cfg: InspectionConfig, device: Optional[str] = None) -> None:
        self.cfg = cfg
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._dino_proc = None
        self._dino_model = None
        self._depth_proc = None
        self._depth_model = None
        self._token_cache: "OrderedDict[bytes, torch.Tensor]" = OrderedDict()

    def _ensure_dino(self) -> None:
        if self._dino_model is None:
            self._dino_proc = _load_hf_model(AutoImageProcessor, self.cfg.dino_model_id)
            self._dino_model = _load_hf_model(AutoModel, self.cfg.dino_model_id).eval().to(self.device)

    def _ensure_depth(self) -> None:
        if self._depth_model is None:
            self._depth_proc = _load_hf_model(AutoImageProcessor, self.cfg.depth_model_id)
            self._depth_model = _load_hf_model(AutoModelForDepthEstimation, self.cfg.depth_model_id).eval().to(self.device)

    @torch.no_grad()
    def predict_relative_depth(self, real_bgr: np.ndarray, assembly_mask: np.ndarray) -> np.ndarray:
        """Estimate normalized monocular relief map (higher = closer to camera)."""
        self._ensure_depth()
        h, w = real_bgr.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(real_bgr, cv2.COLOR_BGR2RGB))
        inputs = self._depth_proc(images=pil, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        pred = self._depth_model(**inputs).predicted_depth
        depth = (
            F.interpolate(pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False)
            .squeeze()
            .cpu()
            .numpy()
        )
        fg = assembly_mask > 0
        if fg.any():
            mean = float(depth[fg].mean())
            std = max(float(depth[fg].std()), 1e-4)
        else:
            mean, std = float(depth.mean()), max(float(depth.std()), 1e-4)
        return ((depth - mean) / std).astype(np.float32)

    @torch.no_grad()
    def extract_patch_tokens(self, crops_bgr: List[np.ndarray]) -> torch.Tensor:
        """Compute L2-normalized spatial DINOv2 patch tokens (N, G, G, C) with content caching."""
        if not crops_bgr:
            return torch.empty(0)
        size = self.cfg.dino_crop_size
        grid = size // 14

        keys: List[bytes] = []
        cached: Dict[int, torch.Tensor] = {}
        missing_idx: List[int] = []
        for idx, c in enumerate(crops_bgr):
            h = hashlib.blake2b(digest_size=16)
            h.update(f"{size}:{c.shape}".encode("ascii"))
            h.update(np.ascontiguousarray(c).data)
            key = h.digest()
            keys.append(key)
            if key in self._token_cache:
                self._token_cache.move_to_end(key)
                cached[idx] = self._token_cache[key]
            else:
                missing_idx.append(idx)

        if missing_idx:
            self._ensure_dino()
            chunk_size = 16
            for start in range(0, len(missing_idx), chunk_size):
                batch_ids = missing_idx[start : start + chunk_size]
                pils = [
                    Image.fromarray(cv2.cvtColor(crops_bgr[i], cv2.COLOR_BGR2RGB))
                    for i in batch_ids
                ]
                inputs = self._dino_proc(
                    images=pils,
                    size={"height": size, "width": size},
                    do_center_crop=False,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                tokens = self._dino_model(**inputs).last_hidden_state[:, 1:, :]
                tokens = F.normalize(tokens, dim=-1).cpu().view(len(batch_ids), grid, grid, -1)
                for j, orig_idx in enumerate(batch_ids):
                    t = tokens[j]
                    k = keys[orig_idx]
                    cached[orig_idx] = t
                    self._token_cache[k] = t
                    if len(self._token_cache) > 256:
                        self._token_cache.popitem(last=False)

        return torch.stack([cached[i] for i in range(len(crops_bgr))], dim=0)


def compute_masked_dino_similarity(
    cad_tokens: torch.Tensor,
    real_tokens: torch.Tensor,
    mask_crop: np.ndarray,
) -> Tuple[float, torch.Tensor]:
    """Pool DINOv2 patch tokens over a part mask with +/-1 patch shift tolerance."""
    grid = cad_tokens.shape[0]
    m_work = mask_crop.astype(np.uint8)
    # Erode slightly on large parts so adjacent washers/borders don't dominate interior tokens
    if int(m_work.sum()) > 1200:
        eroded = cv2.erode(m_work, np.ones((7, 7), np.uint8))
        if int(eroded.sum()) >= 400:
            m_work = eroded

    m_grid = cv2.resize(m_work.astype(np.float32), (grid, grid), interpolation=cv2.INTER_AREA)
    if float(m_grid.sum()) < 1e-3:
        m_dil = cv2.dilate(mask_crop.astype(np.uint8), np.ones((15, 15), np.uint8))
        m_grid = cv2.resize(m_dil.astype(np.float32), (grid, grid), interpolation=cv2.INTER_AREA)

    w = torch.from_numpy(m_grid / (float(m_grid.sum()) + 1e-6)).unsqueeze(-1)
    f_cad = F.normalize((cad_tokens * w).sum(dim=(0, 1)), dim=-1)

    best_sim = -1.0
    best_real_vec = F.normalize((real_tokens * w).sum(dim=(0, 1)), dim=-1)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            shifted = torch.roll(real_tokens, shifts=(dy, dx), dims=(0, 1))
            f_real = F.normalize((shifted * w).sum(dim=(0, 1)), dim=-1)
            sim = float((f_cad * f_real).sum().item())
            if sim > best_sim:
                best_sim = sim
                best_real_vec = f_real

    return best_sim, best_real_vec


def compute_local_depth_relief(
    depth_norm: np.ndarray,
    part_mask_shifted: np.ndarray,
    support_mask: np.ndarray,
    exterior_frac: float,
) -> float:
    """Measure surface protrusion (+) or recess (-) relative to the supporting surface."""
    if exterior_frac > 0.20:
        # Part protrudes off the assembly edge into distant background; skip support-plane diff
        return 0.0
    inner = part_mask_shifted > 0
    if not inner.any():
        return 0.0

    k_in = np.ones((11, 11), np.uint8)
    k_out = np.ones((35, 35), np.uint8)
    ring = (
        (cv2.dilate(part_mask_shifted.astype(np.uint8), k_out) > 0)
        & (cv2.dilate(part_mask_shifted.astype(np.uint8), k_in) == 0)
        & (support_mask > 0)
    )
    if int(ring.sum()) < 25:
        return 0.0

    return float(depth_norm[inner].mean() - np.median(depth_norm[ring]))
