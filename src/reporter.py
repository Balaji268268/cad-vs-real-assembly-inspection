"""Structured JSON, CSV, and static HTML report generation."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Dict, List

from .config import ABSENT, NOT_VISIBLE, PRESENT, InspectionReport


def export_single_report(out_dir: str | Path, report: InspectionReport) -> Dict[str, str]:
    """Write per-image JSON and CSV inspection reports."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = report.sample_id

    json_file = out / f"{stem}_report.json"
    with json_file.open("w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, indent=2)

    csv_file = out / f"{stem}_report.csv"
    with csv_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "stencil_value", "name", "visible_in_cad", "status", "confidence", "confidence_band",
            "category", "presence_score", "dino_cad", "dino_sibling", "depth_relief",
            "edge_support", "detail_snr", "ps2_status", "ps2_residual_px", "ps2_scale_ratio", "reason"
        ])
        for p in report.parts:
            sc = p.scores
            writer.writerow([
                p.stencil_value, p.name, p.visible_in_cad, p.status, p.confidence, p.confidence_band,
                p.category, sc.get("presence_score", ""), sc.get("dino_cad", ""),
                sc.get("dino_sibling", ""), sc.get("depth_relief", ""), sc.get("edge_support", ""),
                sc.get("detail_snr", ""), p.ps2_status or "", p.ps2_residual_px or "",
                p.ps2_scale_ratio or "", p.reason,
            ])

    return {"json": str(json_file), "csv": str(csv_file)}


def export_batch_summary(
    out_dir: str | Path,
    reports: List[InspectionReport],
    visuals_by_id: Dict[str, Dict[str, str]],
) -> Dict[str, str]:
    """Write consolidated summary JSON, CSV, and self-contained HTML inspection gallery."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary_json = out / "summary.json"
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump([r.to_dict() for r in reports], f, indent=2)

    summary_csv = out / "summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sample_id", "case_group", "present", "absent", "not_visible", "absent_parts",
            "align_method", "align_score", "elapsed_sec"
        ])
        for r in reports:
            abs_names = "; ".join(p.name for p in r.parts if p.status == ABSENT)
            writer.writerow([
                r.sample_id, r.case_group, r.summary.get("present", 0), r.summary.get("absent", 0),
                r.summary.get("not_visible", 0), abs_names,
                r.alignment.get("method", ""), r.alignment.get("aligned_score", ""),
                round(r.elapsed_sec, 2),
            ])

    cards = []
    for r in reports:
        vis = visuals_by_id.get(r.sample_id, {})
        panel_rel = Path(vis.get("submission_panel", "")).name if vis.get("submission_panel") else ""
        abs_list = [p for p in r.parts if p.status == ABSENT]
        ps2_list = [p for p in r.parts if p.status == PRESENT and p.ps2_status in ("MISPLACED", "WRONG_SIZE")]
        badge_cls = "badge-fail" if abs_list else "badge-pass"
        badge_txt = f"FAIL ({len(abs_list)} absent)" if abs_list else (f"PASS ({len(ps2_list)} PS2 alert)" if ps2_list else "PASS (all visible present)")
        abs_html = (
            ", ".join(f"<code>#{p.stencil_value} {html.escape(p.name)}</code>" for p in abs_list)
            if abs_list
            else "None"
        )
        ps2_html = (
            ", ".join(f"<code>#{p.stencil_value} {html.escape(p.name)} ({p.ps2_status})</code>" for p in ps2_list)
            if ps2_list
            else f"{r.ps2_summary.get('OK', 0)} OK (0 issues)"
        )
        unl_list = r.unlisted_anomalies or []
        unl_html = (
            f"1+ detected ({html.escape(str(unl_list[0].get('bbox_xyxy', '')))} extra physical hardware absent in CAD mask)"
            if unl_list
            else "None"
        )
        rows_html = "\n".join(
            f"<tr><td>#{p.stencil_value}</td><td>{html.escape(p.name)}</td>"
            f"<td class='st-{p.status.lower()}'>{p.status}</td>"
            f"<td>{p.confidence:.2f} ({p.confidence_band})</td>"
            f"<td>{p.ps2_status or '-'}</td>"
            f"<td>{html.escape(p.reason)}</td></tr>"
            for p in r.parts
            if p.visible_in_cad
        )
        img_tag = f"<img src='{html.escape(panel_rel)}' alt='{html.escape(r.sample_id)}'>" if panel_rel else ""
        cards.append(f"""
        <section class="case-card">
          <div class="case-head">
            <div>
              <h2>{html.escape(r.sample_id)}</h2>
              <p class="meta">Present: {r.summary['present']} | Absent: {r.summary['absent']} | Occluded: {r.summary['not_visible']} | Align: {html.escape(str(r.alignment.get('method')))} | {r.elapsed_sec:.2f}s</p>
            </div>
            <span class="badge {badge_cls}">{badge_txt}</span>
          </div>
          <p class="absent-line"><strong>Flagged Absent (PS1):</strong> {abs_html} &nbsp;|&nbsp; <strong>PS2 Location/Size:</strong> {ps2_html} &nbsp;|&nbsp; <strong>Unlisted:</strong> {unl_html}</p>
          {img_tag}
          <details>
            <summary>Show all {r.summary['present'] + r.summary['absent']} visible parts</summary>
            <table>
              <thead><tr><th>ID</th><th>Part Name</th><th>Status</th><th>Confidence</th><th>PS2 Check</th><th>Evidence</th></tr></thead>
              <tbody>{rows_html}</tbody>
            </table>
          </details>
        </section>
        """)

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>CAD vs Real Assembly Inspection Report</title>
<style>
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:32px; }}
  main {{ max-width:1280px; margin:0 auto; }}
  h1 {{ font-family: 'Georgia', serif; font-size:26px; margin:0 0 6px; color:#0f172a; }}
  .sub {{ color:#475569; margin:0 0 24px; font-size:13.5px; }}
  .case-card {{ background:#fff; border:1px solid #cbd5e1; border-radius:4px; padding:22px; margin-bottom:24px; }}
  .case-head {{ display:flex; justify-content:space-between; align-items:flex-start; gap:16px; }}
  .case-head h2 {{ margin:0 0 4px; font-family:'Georgia', serif; font-size:18px; }}
  .meta {{ margin:0; color:#475569; font-size:12.5px; }}
  .badge {{ padding:4px 10px; border-radius:3px; font-size:11.5px; font-weight:700; border:1px solid transparent; }}
  .badge-pass {{ background:#f0fdf4; color:#166534; border-color:#bbf7d0; }}
  .badge-fail {{ background:#fef2f2; color:#991b1b; border-color:#fecaca; }}
  .absent-line {{ margin:12px 0; font-size:13.5px; color:#1e293b; }}
  img {{ width:100%; height:auto; border:1px solid #e2e8f0; border-radius:2px; margin-top:8px; }}
  details {{ margin-top:14px; }}
  summary {{ cursor:pointer; font-weight:600; font-size:13.5px; color:#1b365d; }}
  table {{ width:100%; border-collapse:collapse; margin-top:10px; font-size:12.5px; }}
  th, td {{ border-bottom:1px solid #e2e8f0; padding:7px 8px; text-align:left; }}
  th {{ background:#ffffff; border-bottom:2px solid #0f172a; font-size:11.5px; text-transform:uppercase; color:#475569; }}
  .st-present {{ color:#166534; font-weight:600; }}
  .st-absent {{ color:#991b1b; font-weight:700; }}
</style>
</head>
<body>
  <main>
    <h1>CAD vs Real Assembly Inspection Summary</h1>
    <p class="sub">DINOv2 ViT-S/14 + Depth Anything V2 3D Surface Relief + Oriented Edge Geometry</p>
    {''.join(cards)}
  </main>
</body>
</html>"""

    html_file = out / "report.html"
    html_file.write_text(html_doc, encoding="utf-8")
    return {"summary_json": str(summary_json), "summary_csv": str(summary_csv), "html": str(html_file)}
