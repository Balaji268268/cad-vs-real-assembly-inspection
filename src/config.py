"""Configuration, constants, and typed result dataclasses for CAD-vs-Real inspection."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


PRESENT = "PRESENT"
ABSENT = "ABSENT"
NOT_VISIBLE = "NOT_VISIBLE"

PS2_OK = "OK"
PS2_MISPLACED = "MISPLACED"
PS2_WRONG_SIZE = "WRONG_SIZE"
PS2_CANNOT_JUDGE = "CANNOT_JUDGE"


@dataclass(frozen=True)
class InspectionConfig:
    """Central thresholds and runtime parameters for PS1 presence and PS2 placement."""

    work_max_dim: int = 1600
    min_cc_area_frac: float = 0.0001
    min_cc_area_px: int = 250
    panel_area_frac: float = 0.05

    # Alignment & local refinement
    enable_registration: bool = True
    local_shift_frac: float = 0.20
    local_shift_min_px: int = 20
    local_shift_max_px: int = 38

    # Foundation models (cached locally via Hugging Face transformers)
    dino_model_id: str = "facebook/dinov2-small"
    depth_model_id: str = "depth-anything/Depth-Anything-V2-Small-hf"
    dino_crop_size: int = 224
    use_foundation_models: bool = True
    use_depth: bool = True
    check_unlisted: bool = True

    # Decision threshold on fused presence score [0, 1]
    presence_threshold: float = 0.52
    low_conf_margin: float = 0.12

    # PS2 2D/2.5D prototype tolerances (fraction of part diameter / sibling ratio)
    enable_ps2_check: bool = True
    ps2_position_tol_rel: float = 0.16
    ps2_size_tol_rel: float = 0.10
    ps2_min_siblings: int = 3
    ps2_max_loc_uncertainty: float = 0.18


@dataclass
class PartInspectionResult:
    """Structured inspection outcome for a single CAD manifest component."""

    name: str
    stencil_value: int
    visible_in_cad: bool
    status: str  # PRESENT | ABSENT | NOT_VISIBLE
    confidence: float  # Decision confidence [0, 1]
    confidence_band: str  # high | low | n/a
    reason: str
    category: str  # structural_panel | fastener_or_detail | occluded
    bbox_xyxy: Optional[Tuple[int, int, int, int]] = None
    visible_px: int = 0
    raw_px: int = 0
    support_stencil: int = 0
    scores: Dict[str, float] = field(default_factory=dict)
    # PS2 prototype fields
    ps2_status: Optional[str] = None
    ps2_reason: str = ""
    ps2_residual_px: Optional[float] = None
    ps2_residual_rel: Optional[float] = None
    ps2_scale_ratio: Optional[float] = None
    ps2_offset_xy: Optional[Tuple[float, float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class InspectionReport:
    """Full inspection report for one CAD-vs-Real image pair."""

    sample_id: str
    case_group: str
    real_path: str
    cad_path: str
    mask_path: str
    json_path: str
    image_size_wh: Tuple[int, int]
    elapsed_sec: float
    alignment: Dict[str, Any]
    summary: Dict[str, int]
    ps2_summary: Dict[str, int]
    warnings: List[str]
    parts: List[PartInspectionResult]
    unlisted_anomalies: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "case_group": self.case_group,
            "real_path": self.real_path,
            "cad_path": self.cad_path,
            "mask_path": self.mask_path,
            "json_path": self.json_path,
            "image_size_wh": list(self.image_size_wh),
            "elapsed_sec": round(self.elapsed_sec, 3),
            "alignment": self.alignment,
            "summary": self.summary,
            "ps2_summary": self.ps2_summary,
            "warnings": self.warnings,
            "unlisted_anomalies": self.unlisted_anomalies,
            "parts": [p.to_dict() for p in self.parts],
        }
