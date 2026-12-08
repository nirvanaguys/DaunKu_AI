"""FastAPI REST service for DaunKu AI inference (Stage 12).

Endpoints:
  - GET  /health
  - GET  /model-info
  - POST /predict

Privacy & Safety:
  - Uploaded images are processed strictly in memory and never written to disk.
  - No secrets or credentials are stored in source code.
"""

from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ..inference.pipeline import DaunKuInferencePipeline
from ..inference.schemas import InferenceResponse, TerminalResultState

ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "application/octet-stream",  # Fallback untuk beberapa mobile client; tetap divalidasi biner oleh PIL
}


def _parse_cors_origins() -> List[str]:
    raw = os.getenv("DAUNKU_CORS_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [item.strip() for item in raw.split(",") if item.strip()]


def create_app(
    pipeline: Optional[DaunKuInferencePipeline] = None,
    project_root: Optional[Path] = None,
    auto_load_on_startup: bool = True,
) -> FastAPI:
    state: Dict[str, Any] = {"pipeline": pipeline}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["pipeline"] is None:
            state["pipeline"] = DaunKuInferencePipeline(
                project_root=project_root,
                auto_load_models=auto_load_on_startup,
            )
        elif auto_load_on_startup and not state["pipeline"].registry.is_loaded:
            state["pipeline"].registry.load_all()
        yield

    api = FastAPI(
        title="DaunKu AI Service",
        version="0.1.1",
        description=(
            "Layanan REST API inferensi DaunKu AI (Two-Layer Non-Plant Gatekeeper, Task 1 Species ID, "
            "Task 2 Condition, Task 3 Disease/Symptom, optional Task 4A Detection, & Care Knowledge Base)."
        ),
        lifespan=lifespan,
    )

    api.add_middleware(
        CORSMiddleware,
        allow_origins=_parse_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    def _get_pipeline() -> DaunKuInferencePipeline:
        if state["pipeline"] is None:
            state["pipeline"] = DaunKuInferencePipeline(
                project_root=project_root,
                auto_load_models=auto_load_on_startup,
            )
        return state["pipeline"]

    @api.get("/health", tags=["system"])
    def health() -> Dict[str, Any]:
        pipe = _get_pipeline()
        return {
            "status": "ok",
            "service": "daunku_ai",
            "model_version": pipe.model_version,
            "models_loaded": pipe.registry.is_loaded,
            "device": str(pipe.registry.device),
        }

    @api.get("/model-info", tags=["system"])
    def model_info() -> Dict[str, Any]:
        pipe = _get_pipeline()
        info = pipe.registry.get_model_info()
        sp_cat = pipe.kb.get("species_catalog", {})
        in_scope = sum(1 for v in sp_cat.values() if v.get("pathology_supported"))
        info["scope"] = {
            "supported_single_species": len(sp_cat),
            "pathology_supported_species": in_scope,
            "out_of_pathology_scope_species": len(sp_cat) - in_scope,
            "supported_disease_classes": len(pipe.kb.get("condition_entries", {})),
            "terminal_result_states": list(pipe.kb.get("terminal_state_responses", {}).keys()),
        }
        info["privacy_policy"] = "Uploaded images are processed in-memory only and are never saved to disk."
        info["disclaimer"] = pipe.disclaimer
        return info

    @api.post("/predict", response_model=InferenceResponse, tags=["inference"])
    async def predict(file: UploadFile = File(...)) -> JSONResponse:
        pipe = _get_pipeline()
        content_type = (file.content_type or "").lower().strip()

        # Tolak MIME type yang jelas bukan gambar sebelum membaca seluruh payload
        if content_type and content_type not in ALLOWED_CONTENT_TYPES:
            resp = pipe._build_invalid_response(
                error_code="UNSUPPORTED_MIME_TYPE",
                error_message=f"Tipe MIME '{content_type}' tidak didukung. Unggah gambar image/jpeg atau image/png.",
            )
            return JSONResponse(status_code=415, content=resp.model_dump(mode="json"))

        max_bytes = int(pipe.config["input_validation"]["max_file_size_bytes"])
        # Baca maksimal max_bytes + 1 untuk mencegah konsumsi memori berlebih
        raw_bytes = await file.read(max_bytes + 1)
        await file.close()

        if len(raw_bytes) > max_bytes:
            max_mb = max_bytes / (1024 * 1024)
            resp = pipe._build_invalid_response(
                error_code="FILE_TOO_LARGE",
                error_message=f"Ukuran file melebihi batas maksimal ({max_mb:.1f} MB).",
            )
            return JSONResponse(status_code=413, content=resp.model_dump(mode="json"))

        result = pipe.predict_bytes(raw_bytes=raw_bytes, filename=file.filename)
        if result.result_state == TerminalResultState.INVALID_INPUT:
            return JSONResponse(status_code=422, content=result.model_dump(mode="json"))

        return JSONResponse(status_code=200, content=result.model_dump(mode="json"))

    return api


app = create_app(auto_load_on_startup=True)
