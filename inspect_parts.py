"""CLI entry point for CAD-vs-Real part presence and PS2 placement inspection."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config import ABSENT, InspectionConfig
from src.pipeline import InspectionPipeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Inspect physical assembly photos against CAD render, stencil mask, and part JSON."
    )
    p.add_argument("--data", type=str, default="data/AI_sample_CAD", help="Dataset root folder (batch mode).")
    p.add_argument("--real", type=str, help="Explicit path to Real image (<>_Real.jpeg or BG_*.png).")
    p.add_argument("--cad", type=str, help="Explicit path to CAD render (<>_CAD.png or FG_*.png).")
    p.add_argument("--mask", type=str, help="Explicit path to stencil mask (<>_Mask.png or Mask_*.bmp).")
    p.add_argument("--json", type=str, help="Explicit path to part JSON (<>_PartNamesToPixelMap.json or 0000.json).")
    p.add_argument("--out", type=str, default="output", help="Output folder for screenshots and reports.")
    p.add_argument("--threshold", type=float, default=0.52, help="Presence score cutoff [0..1].")
    p.add_argument("--no-ps2", action="store_true", help="Disable Problem 2 location/scale check.")
    p.add_argument("--no-foundation", action="store_true", help="Disable DINOv2 & Depth Anything V2 (fast geometry mode).")
    return p


def main() -> int:
    args = build_parser().parse_args()
    cfg = InspectionConfig(
        presence_threshold=args.threshold,
        enable_ps2_check=not args.no_ps2,
        use_foundation_models=not args.no_foundation,
    )
    pipeline = InspectionPipeline(cfg)

    explicit = [args.real, args.cad, args.mask, args.json]
    if any(explicit):
        if not all(explicit):
            print("Error: --real, --cad, --mask, and --json must all be provided together.", file=sys.stderr)
            return 2
        report, artifacts = pipeline.inspect_files(
            real_path=args.real,
            cad_path=args.cad,
            mask_path=args.mask,
            json_path=args.json,
            out_dir=args.out,
        )
        reports = [report]
        print(f"Saved submission panel: {artifacts.get('submission_panel')}")
    else:
        reports, batch = pipeline.run_batch(args.data, args.out)
        print(f"Saved HTML report: {batch['html']}")

    print("\n=== INSPECTION SUMMARY ===")
    for rep in reports:
        abs_parts = [f"#{p.stencil_value} {p.name}" for p in rep.parts if p.status == ABSENT]
        print(
            f"{rep.sample_id:<34s} | Present={rep.summary['present']:2d} "
            f"Absent={rep.summary['absent']:2d} Occluded={rep.summary['not_visible']:2d} "
            f"({rep.elapsed_sec:.2f}s) | Missing: {abs_parts if abs_parts else 'None'}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
