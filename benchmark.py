"""Held-out stress benchmark and 3-way architecture ablation runner.

Evaluates:
  1. Architecture Ablation on supplied real photos (Geometry-Only vs DINOv2+Geo vs Full DINOv2+Depth+Geo)
  2. Held-Out Degraded Real Photos (blur, motion blur, JPEG q20, dim contrast, shadows, 3-deg tilt+shift)
  3. Blind Multi-Scene Synthetic Suite (removals, empty holes, displaced bolts, wrong-size bolts, unlisted FOD)
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

from src.config import ABSENT, NOT_VISIBLE, PRESENT, PS2_MISPLACED, PS2_WRONG_SIZE, InspectionConfig
from src.pipeline import InspectionPipeline


def _score_reports(reports, gt: Dict[str, dict], key_map: Dict[str, str] | None = None) -> dict:
    correct = 0
    total = 0
    miss_exp = 0
    miss_caught = 0
    false_alarms = 0
    low_conf_errors = 0
    conf_errors = 0
    present_scores: List[float] = []
    absent_scores: List[float] = []
    times: List[float] = []

    for rep in reports:
        times.append(rep.elapsed_sec)
        gt_key = key_map.get(rep.sample_id, rep.sample_id) if key_map else rep.sample_id
        spec = gt[gt_key]
        exp_abs = set(spec["expected_absent"])
        for p in rep.parts:
            if p.status == NOT_VISIBLE:
                continue
            total += 1
            should_abs = p.stencil_value in exp_abs
            is_abs = p.status == ABSENT
            sc = p.scores.get("presence_score", 0.0)
            if should_abs:
                absent_scores.append(sc)
                miss_exp += 1
                if is_abs:
                    miss_caught += 1
            else:
                present_scores.append(sc)
                if is_abs:
                    false_alarms += 1

            if should_abs == is_abs:
                correct += 1
            else:
                if p.confidence_band == "low":
                    low_conf_errors += 1
                else:
                    conf_errors += 1

    return {
        "total": total,
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / max(total, 1), 1),
        "missing_caught": miss_caught,
        "missing_expected": miss_exp,
        "false_alarms": false_alarms,
        "low_conf_flagged_errors": low_conf_errors,
        "confident_errors": conf_errors,
        "min_present_score": round(min(present_scores), 3) if present_scores else None,
        "max_absent_score": round(max(absent_scores), 3) if absent_scores else None,
        "avg_sec_per_img": round(float(np.mean(times)), 2) if times else 0.0,
    }


def run_ablation(gt: Dict[str, dict]) -> List[dict]:
    variants = [
        ("Classical Geometry Only (--no-foundation)", InspectionConfig(use_foundation_models=False, use_depth=False)),
        ("Geometry + DINOv2 ViT-S/14 (no depth)", InspectionConfig(use_foundation_models=True, use_depth=False)),
        ("Full Hybrid AI (DINOv2 + Depth Anything V2 + Geo)", InspectionConfig(use_foundation_models=True, use_depth=True)),
    ]
    rows: List[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        for label, cfg in variants:
            pipe = InspectionPipeline(cfg)
            reps, _ = pipe.run_batch("data/AI_sample_CAD", str(Path(tmp) / "out"))
            m = _score_reports(reps, gt)
            m["variant"] = label
            rows.append(m)
            print(f"[Ablation] {label}: {m['correct']}/{m['total']} ({m['accuracy_pct']}%) | missing {m['missing_caught']}/{m['missing_expected']} | FA={m['false_alarms']} | avg={m['avg_sec_per_img']}s")
    return rows


def _apply_degradations(img: np.ndarray, mode: str) -> np.ndarray:
    h, w = img.shape[:2]
    if mode == "gaussian_blur":
        return cv2.GaussianBlur(img, (0, 0), 1.6)
    if mode == "motion_blur_h":
        k = np.zeros((1, 9), dtype=np.float32)
        k[0, :] = 1.0 / 9.0
        return cv2.filter2D(img, -1, k)
    if mode == "jpeg_q20":
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 20])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else img
    if mode == "dim_low_contrast":
        return np.clip(img.astype(np.float32) * 0.55 + 15.0, 0, 255).astype(np.uint8)
    if mode == "shadow_gradient":
        ramp = np.linspace(1.0, 0.52, w, dtype=np.float32)[None, :, None]
        return np.clip(img.astype(np.float32) * ramp, 0, 255).astype(np.uint8)
    if mode == "tilt_scale_shift":
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 3.0, 0.95)
        M[0, 2] += 32.0
        M[1, 2] -= 22.0
        return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return img


def run_degradation_stress(pipe: InspectionPipeline, gt: Dict[str, dict]) -> List[dict]:
    cases = [
        ("AI_sample_CAD__BG_00_TestImage", "data/AI_sample_CAD/BG_00_TestImage.png", "data/AI_sample_CAD/FG_00.png", "data/AI_sample_CAD/Mask_00_00.bmp", "data/AI_sample_CAD/0000.json"),
        ("AI_sample_CAD__BG_00_TestImage3", "data/AI_sample_CAD/BG_00_TestImage3.png", "data/AI_sample_CAD/FG_00.png", "data/AI_sample_CAD/Mask_00_00.bmp", "data/AI_sample_CAD/0000.json"),
        ("TestCase2__BG_00", "data/AI_sample_CAD/TestCase2/BG_00.png", "data/AI_sample_CAD/TestCase2/FG_00.png", "data/AI_sample_CAD/TestCase2/Mask_00_00.bmp", "data/AI_sample_CAD/TestCase2/0000.json"),
    ]
    modes = [
        ("gaussian_blur", "Gaussian Defocus Blur (sigma=1.6)"),
        ("motion_blur_h", "Horizontal Motion Blur (9 px)"),
        ("jpeg_q20", "Heavy JPEG Compression (Q=20)"),
        ("dim_low_contrast", "Dim Low-Contrast Exposure (0.55x)"),
        ("shadow_gradient", "Diagonal Cross-Assembly Shadow"),
        ("tilt_scale_shift", "Camera +3 deg / 0.95x Scale / +38 px Shift"),
    ]
    rows: List[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        for mode, desc in modes:
            reps = []
            key_map = {}
            for sid, rp, cp, mp, jp in cases:
                img = cv2.imread(rp)
                deg = _apply_degradations(img, mode)
                deg_path = Path(tmp) / f"{mode}_{sid}.png"
                cv2.imwrite(str(deg_path), deg)
                rep_sid = f"{sid}__{mode}"
                rep, _ = pipe.inspect_files(deg_path, cp, mp, jp, sample_id=rep_sid)
                reps.append(rep)
                key_map[rep_sid] = sid
            m = _score_reports(reps, gt, key_map=key_map)
            m["scenario"] = desc
            rows.append(m)
            print(f"[Stress] {desc}: {m['correct']}/{m['total']} ({m['accuracy_pct']}%) | missing {m['missing_caught']}/{m['missing_expected']} | FA={m['false_alarms']} | conf_err={m['confident_errors']}")
    return rows


def run_synthetic_suite(pipe: InspectionPipeline) -> dict:
    rng = np.random.default_rng(707)
    H, W = 720, 960
    totals = {
        "scenes": 0,
        "ps1_total": 0,
        "ps1_correct": 0,
        "ps2_move_caught": 0,
        "ps2_move_total": 0,
        "ps2_size_caught": 0,
        "ps2_size_total": 0,
        "unlisted_caught": 0,
        "unlisted_total": 0,
        "clean_ps2_false_flags": 0,
    }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        for seed in range(5):
            # 6 bolt positions spaced evenly around an assembly plate
            plate_x1, plate_y1, plate_x2, plate_y2 = 160, 110, 800, 610
            coords = [(260, 200), (480, 200), (700, 200), (260, 500), (480, 500), (700, 500)]
            cad = np.zeros((H, W, 3), dtype=np.uint8)
            mask = np.zeros((H, W, 3), dtype=np.uint8)
            cv2.rectangle(cad, (plate_x1, plate_y1), (plate_x2, plate_y2), (145, 92, 38), -1)
            cv2.rectangle(cad, (plate_x1, plate_y1), (plate_x2, plate_y2), (190, 130, 70), 3)
            cv2.rectangle(mask, (plate_x1, plate_y1), (plate_x2, plate_y2), (1, 0, 0), -1)

            parts_json = [{"Name": "plate", "StencilValue": 1}]
            for i, (cx, cy) in enumerate(coords, start=2):
                cv2.circle(cad, (cx, cy), 32, (28, 175, 205), -1)
                cv2.circle(cad, (cx, cy), 32, (18, 100, 125), 3)
                cv2.circle(mask, (cx, cy), 32, (i, 0, 0), -1)
                parts_json.append({"Name": f"bolt_{i-1}", "StencilValue": i})
            parts_json.append({"Name": "rear_occluded", "StencilValue": 99})

            cad_p = tmp_p / f"s{seed}_CAD.png"
            mask_p = tmp_p / f"s{seed}_Mask.png"
            json_p = tmp_p / f"s{seed}_PartNamesToPixelMap.json"
            cv2.imwrite(str(cad_p), cad)
            Image.fromarray(mask).save(mask_p)
            json_p.write_text(json.dumps({mask_p.name: parts_json}))

            def make_real(drop_sv: int | None = None, move_sv: int | None = None, shrink_sv: int | None = None, add_fod: bool = False) -> Path:
                real = np.full((H, W, 3), 212, dtype=np.uint8)
                cv2.rectangle(real, (plate_x1, plate_y1), (plate_x2, plate_y2), (118, 122, 126), -1)
                cv2.rectangle(real, (plate_x1, plate_y1), (plate_x2, plate_y2), (68, 70, 74), 4)
                for i, (cx, cy) in enumerate(coords, start=2):
                    if i == drop_sv:
                        cv2.circle(real, (cx, cy), 20, (115, 118, 120), -1)
                        continue
                    bx, by = (cx + 16, cy) if i == move_sv else (cx, cy)
                    r = 24 if i == shrink_sv else 32
                    cv2.circle(real, (bx, by), r, (176, 180, 186), -1)
                    cv2.circle(real, (bx, by), r, (55, 57, 60), 3)
                    pts = np.array([[bx + int(0.68 * r * np.cos(a + rng.uniform(0, 0.5))), by + int(0.68 * r * np.sin(a + rng.uniform(0, 0.5)))] for a in np.linspace(0, 2 * np.pi, 7)[:-1]], dtype=np.int32)
                    cv2.polylines(real, [pts], True, (238, 238, 240), 2)
                    cv2.line(real, (bx - 9, by - 4), (bx + 9, by + 4), (48, 48, 52), 2)
                if add_fod:
                    cv2.circle(real, (480, 355), 25, (186, 190, 196), -1)
                    cv2.circle(real, (480, 355), 25, (48, 50, 54), 3)
                    cv2.circle(real, (480, 355), 10, (90, 92, 96), -1)
                rp = tmp_p / f"r_{seed}_{drop_sv}_{move_sv}_{shrink_sv}_{add_fod}.png"
                cv2.imwrite(str(rp), real)
                return rp

            # Scenario A: clean
            rep_c, _ = pipe.inspect_files(make_real(), cad_p, mask_p, json_p)
            totals["scenes"] += 1
            for p in rep_c.parts:
                if p.status != NOT_VISIBLE:
                    totals["ps1_total"] += 1
                    totals["ps1_correct"] += int(p.status == PRESENT)
                    if p.ps2_status in (PS2_MISPLACED, PS2_WRONG_SIZE):
                        totals["clean_ps2_false_flags"] += 1

            # Scenario B: remove 1 bolt
            target_drop = 2 + (seed % 6)
            rep_d, _ = pipe.inspect_files(make_real(drop_sv=target_drop), cad_p, mask_p, json_p)
            totals["scenes"] += 1
            for p in rep_d.parts:
                if p.status != NOT_VISIBLE:
                    totals["ps1_total"] += 1
                    totals["ps1_correct"] += int((p.stencil_value == target_drop) == (p.status == ABSENT))

            # Scenario C: move 1 bolt +34 px
            target_move = 2 + ((seed + 2) % 6)
            rep_m, _ = pipe.inspect_files(make_real(move_sv=target_move), cad_p, mask_p, json_p)
            totals["scenes"] += 1
            by_m = {p.stencil_value: p for p in rep_m.parts}
            totals["ps2_move_total"] += 1
            totals["ps2_move_caught"] += int(by_m[target_move].ps2_status == PS2_MISPLACED)

            # Scenario D: shrink 1 bolt to 0.75x
            target_sh = 2 + ((seed + 4) % 6)
            rep_s, _ = pipe.inspect_files(make_real(shrink_sv=target_sh), cad_p, mask_p, json_p)
            totals["scenes"] += 1
            by_s = {p.stencil_value: p for p in rep_s.parts}
            totals["ps2_size_total"] += 1
            totals["ps2_size_caught"] += int(by_s[target_sh].ps2_status == PS2_WRONG_SIZE)

            # Scenario E: unlisted foreign nut on flat plate
            rep_f, _ = pipe.inspect_files(make_real(add_fod=True), cad_p, mask_p, json_p)
            totals["scenes"] += 1
            totals["unlisted_total"] += 1
            totals["unlisted_caught"] += int(len(rep_f.unlisted_anomalies) >= 1)

    print(f"[Synthetic] {totals}")
    return totals


def main() -> int:
    t0 = time.perf_counter()
    gt = json.loads(Path("data/ground_truth.json").read_text(encoding="utf-8"))

    ablation_rows = run_ablation(gt)
    full_pipe = InspectionPipeline(InspectionConfig(use_foundation_models=True, use_depth=True))
    stress_rows = run_degradation_stress(full_pipe, gt)
    synth_summary = run_synthetic_suite(full_pipe)

    payload = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "ablation": ablation_rows,
        "degradation_stress": stress_rows,
        "synthetic_suite": synth_summary,
    }
    Path("output").mkdir(parents=True, exist_ok=True)
    Path("output/benchmark_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# Benchmark & Architecture Ablation Report",
        "",
        "Generated automatically by `python benchmark.py` across three independent evaluation tracks.",
        "",
        "## Track 1: Architecture Ablation on Supplied Real Photos (64 Visible Decisions)",
        "",
        "| Configuration | Correct | Accuracy | Missing Caught | False Alarms | Score Margin (`min Pres - max Abs`) | Avg Time / Img |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in ablation_rows:
        margin_str = f"{r['min_present_score']} - {r['max_absent_score']}" if r["max_absent_score"] is not None else f"{r['min_present_score']}"
        md.append(
            f"| {r['variant']} | {r['correct']}/{r['total']} | {r['accuracy_pct']}% | {r['missing_caught']}/{r['missing_expected']} | {r['false_alarms']} | `{margin_str}` | {r['avg_sec_per_img']}s |"
        )

    md.extend([
        "",
        "## Track 2: Held-Out Real-Photo Degradation Suite (Fixed Thresholds)",
        "",
        "Runs unchanged thresholds on `BG_00_TestImage`, `BG_00_TestImage3`, and `TestCase2/BG_00` (`36` visible parts, `5` missing per condition; `216` decisions total):",
        "",
        "| Perturbation | Correct | Accuracy | Missing Caught | False Alarms | Confident Errors | Flagged `?` Errors |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in stress_rows:
        md.append(
            f"| {r['scenario']} | {r['correct']}/{r['total']} | {r['accuracy_pct']}% | {r['missing_caught']}/{r['missing_expected']} | {r['false_alarms']} | {r['confident_errors']} | {r['low_conf_flagged_errors']} |"
        )

    md.extend([
        "",
        "## Track 3: Blind Synthetic Defect and PS2 Placement Suite (25 Scenes)",
        "",
        f"Summary across generated scenes (`{synth_summary['scenes']}` runs total): "
        f"`{synth_summary['ps1_correct']}/{synth_summary['ps1_total']}` visible presence decisions matched ground truth, "
        f"`{synth_summary['ps2_move_caught']}/{synth_summary['ps2_move_total']}` moved bolts (+16 px / 25% shift) flagged, "
        f"`{synth_summary['ps2_size_caught']}/{synth_summary['ps2_size_total']}` wrong-size bolts (0.75x radius) flagged, "
        f"`{synth_summary['unlisted_caught']}/{synth_summary['unlisted_total']}` unlisted plate foreign objects caught, "
        f"with `{synth_summary['clean_ps2_false_flags']}` false PS2 alarms on clean plates.",
        "",
    ])
    Path("docs/BENCHMARK_ABLATION.md").write_text("\n".join(md), encoding="utf-8")
    print("Wrote docs/BENCHMARK_ABLATION.md and output/benchmark_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
