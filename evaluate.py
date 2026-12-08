"""Evaluate pipeline outputs against ground truth labels across all supplied photos."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.config import ABSENT, NOT_VISIBLE, PRESENT, InspectionConfig
from src.pipeline import InspectionPipeline


def evaluate(data_dir: str = "data/AI_sample_CAD", gt_path: str = "data/ground_truth.json", out_dir: str = "output") -> int:
    gt = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    pipeline = InspectionPipeline(InspectionConfig())
    reports, _ = pipeline.run_batch(data_dir, out_dir)

    total_judged = 0
    total_correct = 0
    total_missing_expected = 0
    total_missing_caught = 0
    false_alarms = 0

    print("\n=== GROUND-TRUTH EVALUATION ===")
    for rep in reports:
        spec = gt.get(rep.sample_id)
        if spec is None:
            print(f"[SKIP] No ground truth entry for {rep.sample_id}")
            continue
        exp_abs = set(spec["expected_absent"])
        vis_parts = [p for p in rep.parts if p.status != NOT_VISIBLE]
        pred_abs = {p.stencil_value for p in vis_parts if p.status == ABSENT}

        correct = 0
        for p in vis_parts:
            should_be_abs = p.stencil_value in exp_abs
            is_abs = p.status == ABSENT
            if should_be_abs == is_abs:
                correct += 1
            elif is_abs and not should_be_abs:
                false_alarms += 1

        total_judged += len(vis_parts)
        total_correct += correct
        total_missing_expected += len(exp_abs)
        total_missing_caught += len(exp_abs & pred_abs)

        status_flag = "PASS" if pred_abs == exp_abs else "FAIL"
        print(
            f"[{status_flag}] {rep.sample_id:<32s} | {correct}/{len(vis_parts)} correct | "
            f"Pred absent={sorted(pred_abs)} | Expected={sorted(exp_abs)} | PS2={rep.ps2_summary}"
        )
        for p in vis_parts:
            sc = p.scores
            ps2 = f"PS2:{p.ps2_status}({p.ps2_residual_px}px,{p.ps2_scale_ratio}x)" if p.ps2_status else ""
            print(
                f"      #{p.stencil_value:2d} {p.name:<38s} -> {p.status:<7s} ({p.confidence:.2f},{p.confidence_band:<4s}) | "
                f"score={sc.get('presence_score', 0):.2f} dino={sc.get('dino_cad', 0):.2f} sib={sc.get('dino_sibling', -1):.2f} "
                f"dz={sc.get('depth_relief', 0):+.3f} edge={sc.get('edge_support', 0):.2f} det={sc.get('detail_snr', 0):.1f} | {ps2}"
            )

    print(
        f"\nSUMMARY: {total_correct}/{total_judged} visible decisions correct "
        f"({100.0 * total_correct / max(total_judged, 1):.1f}%) | "
        f"Missing recall: {total_missing_caught}/{total_missing_expected} | False alarms: {false_alarms}"
    )
    return 0 if total_correct == total_judged else 1


if __name__ == "__main__":
    raise SystemExit(evaluate())
