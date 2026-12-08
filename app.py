"""FastAPI server for interactive CAD-vs-Real inspection and result review."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Dict, List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from src.config import InspectionConfig
from src.io_loader import discover_cases
from src.pipeline import InspectionPipeline


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "AI_sample_CAD"
OUTPUT_DIR = BASE_DIR / "output"
FRONTEND_DIR = BASE_DIR / "frontend"
DOCS_DIR = BASE_DIR / "docs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="CAD-vs-Real Inspection Studio", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

_PIPELINE: InspectionPipeline | None = None


def get_pipeline() -> InspectionPipeline:
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = InspectionPipeline(InspectionConfig())
    return _PIPELINE


def _report_response(report_dict: dict, prefix: str = "/api/outputs") -> dict:
    sid = report_dict["sample_id"]
    return {
        "report": report_dict,
        "images": {
            "submission_panel": f"{prefix}/{sid}_submission_panel.png",
            "cad_annotated": f"{prefix}/{sid}_cad_annotated.jpg",
            "real_annotated": f"{prefix}/{sid}_real_annotated.jpg",
            "absent_only": f"{prefix}/{sid}_absent_only.jpg",
        },
        "downloads": {
            "json": f"{prefix}/{sid}_report.json",
            "csv": f"{prefix}/{sid}_report.csv",
        },
    }


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = FRONTEND_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "models": ["facebook/dinov2-small", "depth-anything/Depth-Anything-V2-Small-hf"],
        "data_dir_exists": DATA_DIR.exists(),
    }


@app.get("/api/samples")
def list_samples() -> dict:
    samples = []
    if DATA_DIR.exists():
        for c in discover_cases(DATA_DIR):
            rep_file = OUTPUT_DIR / f"{c.sample_id}_report.json"
            cached = None
            if rep_file.exists():
                cached = json.loads(rep_file.read_text(encoding="utf-8")).get("summary")
            samples.append({
                "sample_id": c.sample_id,
                "case_group": c.case_group,
                "real_name": c.real_path.name,
                "cached_summary": cached,
            })
    return {"samples": samples, "has_pdf": (OUTPUT_DIR / "VizExperts_Inspection_Submission.pdf").exists()}


@app.post("/api/inspect/sample/{sample_id}")
def inspect_sample(sample_id: str, force: bool = False) -> dict:
    rep_file = OUTPUT_DIR / f"{sample_id}_report.json"
    if rep_file.exists() and not force:
        return _report_response(json.loads(rep_file.read_text(encoding="utf-8")))

    cases = {c.sample_id: c for c in discover_cases(DATA_DIR)} if DATA_DIR.exists() else {}
    if sample_id not in cases:
        raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": f"Unknown sample '{sample_id}'."})

    c = cases[sample_id]
    try:
        report, _ = get_pipeline().inspect_files(
            real_path=c.real_path,
            cad_path=c.cad_path,
            mask_path=c.mask_path,
            json_path=c.json_path,
            sample_id=c.sample_id,
            case_group=c.case_group,
            out_dir=OUTPUT_DIR,
        )
        return _report_response(report.to_dict())
    except Exception as exc:
        raise HTTPException(status_code=422, detail={"code": "INSPECTION_ERROR", "message": str(exc)}) from exc


@app.post("/api/inspect/upload")
async def inspect_upload(
    real: UploadFile = File(...),
    cad: UploadFile = File(...),
    mask: UploadFile = File(...),
    manifest: UploadFile = File(...),
) -> dict:
    upload_id = f"upload_{uuid.uuid4().hex[:10]}"
    up_out = OUTPUT_DIR / "uploads" / upload_id
    up_out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        saved: Dict[str, Path] = {}
        for role, fobj in (("real", real), ("cad", cad), ("mask", mask), ("manifest", manifest)):
            fname = Path(fobj.filename or f"{role}.bin").name
            dest = tmp_dir / f"{role}_{fname}"
            content = await fobj.read()
            if len(content) > 64 * 1024 * 1024:
                raise HTTPException(status_code=422, detail={"code": "FILE_TOO_LARGE", "message": f"{role} exceeds 64 MiB limit."})
            dest.write_bytes(content)
            saved[role] = dest

        try:
            report, _ = get_pipeline().inspect_files(
                real_path=saved["real"],
                cad_path=saved["cad"],
                mask_path=saved["mask"],
                json_path=saved["manifest"],
                sample_id=upload_id,
                case_group="uploaded",
                out_dir=up_out,
            )
            return _report_response(report.to_dict(), prefix=f"/api/outputs/uploads/{upload_id}")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail={"code": "VALIDATION_ERROR", "message": str(exc)}) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail={"code": "SERVER_ERROR", "message": str(exc)}) from exc


@app.get("/api/outputs/{subpath:path}")
def serve_output(subpath: str):
    target = (OUTPUT_DIR / subpath).resolve()
    if OUTPUT_DIR.resolve() not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": "Output file not found."})
    return FileResponse(target)


@app.get("/api/docs/diagram")
def serve_diagram():
    diag = DOCS_DIR / "ps2_architecture_diagram.png"
    if not diag.exists():
        raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": "Architecture diagram not built."})
    return FileResponse(diag)
