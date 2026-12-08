"""Automated API tests for DaunKu AI FastAPI service (Stage 12)."""

import io
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from daunku_ai.api.app import create_app
from daunku_ai.inference.pipeline import DaunKuInferencePipeline


def _make_png_bytes(width: int = 256, height: int = 256, color=(50, 130, 50)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def light_client():
    """FastAPI TestClient without loading heavy .pt weights for validation/error tests."""
    pipe = DaunKuInferencePipeline(project_root=PROJECT_ROOT, auto_load_models=False)
    app = create_app(pipeline=pipe, project_root=PROJECT_ROOT, auto_load_on_startup=False)
    with TestClient(app) as client:
        yield client


def test_health_and_model_info_endpoints(light_client: TestClient):
    r_health = light_client.get("/health")
    assert r_health.status_code == 200
    body_h = r_health.json()
    assert body_h["status"] == "ok"
    assert body_h["service"] == "daunku_ai"
    assert body_h["model_version"] == "0.1.1"

    r_info = light_client.get("/model-info")
    assert r_info.status_code == 200
    body_i = r_info.json()
    assert body_i["scope"]["supported_single_species"] == 68
    assert body_i["scope"]["pathology_supported_species"] == 20
    assert body_i["scope"]["out_of_pathology_scope_species"] == 48
    assert body_i["scope"]["supported_disease_classes"] == 50
    assert "NOT_A_PLANT" in body_i["scope"]["terminal_result_states"]
    assert "privacy_policy" in body_i
    assert "disclaimer" in body_i


def test_predict_validation_errors(light_client: TestClient):
    # 1. Unsupported MIME type -> 415
    r_mime = light_client.post(
        "/predict",
        files={"file": ("notes.pdf", b"%PDF-1.4 fake", "application/pdf")},
    )
    assert r_mime.status_code == 415
    assert r_mime.json()["result_state"] == "INVALID_INPUT"
    assert r_mime.json()["validation"]["error_code"] == "UNSUPPORTED_MIME_TYPE"

    # 2. Empty file -> 422
    r_empty = light_client.post(
        "/predict",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert r_empty.status_code == 422
    assert r_empty.json()["validation"]["error_code"] == "EMPTY_PAYLOAD"

    # 3. Corrupt bytes with valid MIME -> 422
    r_corrupt = light_client.post(
        "/predict",
        files={"file": ("broken.jpg", b"not-a-jpeg-file", "image/jpeg")},
    )
    assert r_corrupt.status_code == 422
    assert r_corrupt.json()["validation"]["error_code"] == "CORRUPT_OR_INVALID_IMAGE"

    # 4. Too small image -> 422
    r_small = light_client.post(
        "/predict",
        files={"file": ("tiny.png", _make_png_bytes(32, 32), "image/png")},
    )
    assert r_small.status_code == 422
    assert r_small.json()["validation"]["error_code"] == "IMAGE_TOO_SMALL"

    # 5. File exceeding 10 MB -> 413
    oversized = b"x" * (10 * 1024 * 1024 + 10)
    r_big = light_client.post(
        "/predict",
        files={"file": ("huge.jpg", oversized, "image/jpeg")},
    )
    assert r_big.status_code == 413
    assert r_big.json()["validation"]["error_code"] == "FILE_TOO_LARGE"


@pytest.mark.skipif(
    not (PROJECT_ROOT / "models/stage8_task1_full_efficientnet_b0_best.pt").is_file(),
    reason="Local trained checkpoints not present in models/",
)
def test_predict_end_to_end_with_real_models():
    dataset_dir = PROJECT_ROOT / "Dataset"
    if not dataset_dir.is_dir():
        pytest.skip("Dataset/ directory not present locally")

    app = create_app(project_root=PROJECT_ROOT, auto_load_on_startup=True)
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["models_loaded"] is True

        va = pd.read_csv(PROJECT_ROOT / "artifacts/splits/validation_manifest.csv", low_memory=False)
        eb_row = va[
            (va["plant_species"] == "Tomato (Solanum lycopersicum)")
            & (va["disease_or_symptom"] == "Early Blight (Alternaria solani)")
        ].iloc[0]
        eb_path = dataset_dir / str(eb_row["relative_path"]).replace("\\", "/")

        r_pred = client.post(
            "/predict",
            files={"file": (eb_path.name, eb_path.read_bytes(), "image/jpeg")},
        )
        assert r_pred.status_code == 200
        body = r_pred.json()
        assert body["status"] == "success"
        assert body["gatekeeper"]["is_plant_passed"] is True
        assert body["plant"]["label"] == "Tomato (Solanum lycopersicum)"
        assert body["care_recommendation"] is not None
        assert body["result_state"] in {
            "DISEASE_INDICATION",
            "UNCERTAIN_DISEASE",
            "HEALTHY",
        }

        # Non-plant image (solid green background) -> HTTP 200 with NOT_A_PLANT
        r_np = client.post(
            "/predict",
            files={"file": ("solid_green.png", _make_png_bytes(320, 320, color=(40, 145, 50)), "image/png")},
        )
        assert r_np.status_code == 200
        body_np = r_np.json()
        assert body_np["status"] == "success"
        assert body_np["result_state"] == "NOT_A_PLANT"
        assert body_np["recommendation_status"] == "rejected_non_plant"
        assert body_np["plant"] is None
        assert body_np["condition"] is None
        assert body_np["disease"] is None
        assert body_np["gatekeeper"]["is_plant_passed"] is False
        assert body_np["care_recommendation"] is not None
