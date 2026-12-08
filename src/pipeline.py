"""Runs single-image and folder-level CAD-vs-Real part inspection."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import (
    ABSENT,
    NOT_VISIBLE,
    PRESENT,
    InspectionConfig,
    InspectionReport,
)
from .detector import detect_all_parts
from .features_foundation import FoundationModelBundle
from .io_loader import SampleCase, discover_cases, validate_and_load_inputs
from .mask_processor import clean_and_extract_regions, warp_regions
from .placement_ps2 import run_ps2_placement_check
from .registration import align_cad_to_real
from .reporter import export_batch_summary, export_single_report
from .visualizer import render_submission_visuals


class InspectionPipeline:
    """Reusable pipeline caching foundation models across multiple inspection images."""

    def __init__(self, cfg: Optional[InspectionConfig] = None) -> None:
        self.cfg = cfg or InspectionConfig()
        self.foundation = FoundationModelBundle(self.cfg) if self.cfg.use_foundation_models else None

    def inspect_files(
        self,
        real_path: str | Path,
        cad_path: str | Path,
        mask_path: str | Path,
        json_path: str | Path,
        sample_id: Optional[str] = None,
        case_group: str = "custom",
        out_dir: Optional[str | Path] = None,
    ) -> Tuple[InspectionReport, Dict[str, str]]:
        """Run PS1 + optional PS2 on one explicit 4-file set."""
        t0 = time.perf_counter()
        real_bgr, cad_bgr, full_mask, specs, warnings = validate_and_load_inputs(
            real_path, cad_path, mask_path, json_path
        )

        fh, fw = real_bgr.shape[:2]
        scale = min(1.0, float(self.cfg.work_max_dim) / float(max(fh, fw)))
        ww, wh = max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))

        real_work = cv2.resize(real_bgr, (ww, wh), interpolation=cv2.INTER_AREA) if scale < 1.0 else real_bgr
        cad_work = cv2.resize(cad_bgr, (ww, wh), interpolation=cv2.INTER_AREA) if scale < 1.0 else cad_bgr

        regions, clean_stencil = clean_and_extract_regions(full_mask, specs, (wh, ww), self.cfg)
        align_info = align_cad_to_real(cad_work, real_work, clean_stencil, enable=self.cfg.enable_registration)

        if align_info.method != "identity_prealigned" and align_info.method != "disabled":
            cad_aligned = cv2.warpAffine(cad_work, align_info.matrix_2x3, (ww, wh), flags=cv2.INTER_LINEAR)
            regions_aligned, stencil_aligned = warp_regions(regions, clean_stencil, align_info.matrix_2x3)
        else:
            cad_aligned = cad_work
            regions_aligned = regions
            stencil_aligned = clean_stencil

        results, geo_cues, diag = detect_all_parts(
            cad_aligned=cad_aligned,
            real_work=real_work,
            stencil_aligned=stencil_aligned,
            regions=regions_aligned,
            cfg=self.cfg,
            scale_to_full=scale,
            foundation=self.foundation,
        )
        ps2_summary = run_ps2_placement_check(results, regions_aligned, geo_cues, self.cfg, scale_to_full=scale)
        blur_sigma_px = float(diag.get("blur_sigma_px", 0.8))
        unlisted = list(diag.get("unlisted_anomalies", []))
        if blur_sigma_px > 2.2:
            warnings.append(f"Noticeable image blur detected (worst-axis sigma={blur_sigma_px:.2f}px); low-confidence bounds widened.")
        for anom in unlisted:
            warnings.append(f"Unlisted panel anomaly at {anom['bbox_xyxy']}: {anom['reason']}")

        summary = {
            "total": len(results),
            "present": sum(1 for r in results if r.status == PRESENT),
            "absent": sum(1 for r in results if r.status == ABSENT),
            "not_visible": sum(1 for r in results if r.status == NOT_VISIBLE),
        }

        sid = sample_id or f"{case_group}__{Path(real_path).stem}"
        report = InspectionReport(
            sample_id=sid,
            case_group=case_group,
            real_path=str(real_path),
            cad_path=str(cad_path),
            mask_path=str(mask_path),
            json_path=str(json_path),
            image_size_wh=(fw, fh),
            elapsed_sec=time.perf_counter() - t0,
            alignment={
                "method": align_info.method,
                "identity_score": align_info.identity_score,
                "aligned_score": align_info.aligned_score,
                "scale": align_info.scale,
                "rotation_deg": align_info.rotation_deg,
                "translation_xy_work": list(align_info.translation_xy),
                "blur_sigma_px": blur_sigma_px,
            },
            summary=summary,
            ps2_summary=ps2_summary,
            warnings=warnings,
            parts=results,
            unlisted_anomalies=unlisted,
        )

        artifacts: Dict[str, str] = {}
        if out_dir is not None:
            offsets = {sv: cue.local_offset_xy for sv, cue in geo_cues.items()}
            vis_paths = render_submission_visuals(
                out_dir=out_dir,
                report=report,
                cad_work=cad_aligned,
                real_work=real_work,
                stencil_aligned=stencil_aligned,
                regions=regions_aligned,
                offsets=offsets,
                unlisted_anomalies=unlisted,
            )
            rep_paths = export_single_report(out_dir, report)
            artifacts.update(vis_paths)
            artifacts.update(rep_paths)

        return report, artifacts

    def run_batch(self, data_root: str | Path, out_dir: str | Path) -> Tuple[List[InspectionReport], Dict[str, str]]:
        """Discover and inspect every CAD-vs-Real sample under data_root."""
        cases: List[SampleCase] = discover_cases(data_root)
        if not cases:
            raise FileNotFoundError(f"No valid CAD-vs-Real cases found under {data_root}")

        reports: List[InspectionReport] = []
        visuals_by_id: Dict[str, Dict[str, str]] = {}
        for case in cases:
            rep, art = self.inspect_files(
                real_path=case.real_path,
                cad_path=case.cad_path,
                mask_path=case.mask_path,
                json_path=case.json_path,
                sample_id=case.sample_id,
                case_group=case.case_group,
                out_dir=out_dir,
            )
            reports.append(rep)
            visuals_by_id[rep.sample_id] = art

        batch_paths = export_batch_summary(out_dir, reports, visuals_by_id)
        return reports, batch_paths
