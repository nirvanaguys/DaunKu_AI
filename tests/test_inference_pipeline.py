"""Unit and end-to-end integration tests for DaunKu AI Inference Pipeline (Stage 11)."""

import io
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from daunku_ai.inference import DaunKuInferencePipeline, DetectionState, TerminalResultState
from daunku_ai.inference.schemas import DetectionMetadata, InputValidationInfo


def _make_png_bytes(width: int = 256, height: int = 256, color=(60, 140, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def pipeline_no_models() -> DaunKuInferencePipeline:
    pipe = DaunKuInferencePipeline(project_root=PROJECT_ROOT, auto_load_models=False)
    t1_map = json.loads((PROJECT_ROOT / "artifacts/splits/task1_pilot/task1_class_mapping.json").read_text(encoding="utf-8"))
    t3_map = json.loads((PROJECT_ROOT / "artifacts/splits/task3_disease/task3_class_mapping.json").read_text(encoding="utf-8"))
    pipe.registry.task1_idx_to_class = {int(k): v for k, v in t1_map["idx_to_class"].items()}
    pipe.registry.task3_idx_to_class = {int(k): v for k, v in t3_map["idx_to_class"].items()}
    return pipe


def test_invalid_inputs_stop_before_models_and_kb(pipeline_no_models: DaunKuInferencePipeline):
    # 1. Empty payload
    r_empty = pipeline_no_models.predict_bytes(b"", filename="leaf.jpg")
    assert r_empty.result_state == TerminalResultState.INVALID_INPUT
    assert r_empty.validation.error_code == "EMPTY_PAYLOAD"
    assert r_empty.care_recommendation is None
    assert r_empty.plant is None

    # 2. Corrupt bytes
    r_corrupt = pipeline_no_models.predict_bytes(b"not-a-valid-image-stream", filename="leaf.jpg")
    assert r_corrupt.result_state == TerminalResultState.INVALID_INPUT
    assert r_corrupt.validation.error_code == "CORRUPT_OR_INVALID_IMAGE"
    assert r_corrupt.care_recommendation is None

    # 3. Too small dimensions
    r_small = pipeline_no_models.predict_bytes(_make_png_bytes(32, 32), filename="tiny.png")
    assert r_small.result_state == TerminalResultState.INVALID_INPUT
    assert r_small.validation.error_code == "IMAGE_TOO_SMALL"

    # 4. Unsupported extension
    r_ext = pipeline_no_models.predict_bytes(_make_png_bytes(256, 256), filename="doc.pdf")
    assert r_ext.result_state == TerminalResultState.INVALID_INPUT
    assert r_ext.validation.error_code == "UNSUPPORTED_EXTENSION"


def test_all_decision_states_deterministically(pipeline_no_models: DaunKuInferencePipeline):
    val_ok = InputValidationInfo(is_valid=True, width=256, height=256, format="PNG")
    det_na = DetectionMetadata(detection_state=DetectionState.DETECTION_NOT_AVAILABLE)

    c2i_t1 = {v: k for k, v in pipeline_no_models.registry.task1_idx_to_class.items()}
    c2i_t3 = {v: k for k, v in pipeline_no_models.registry.task3_idx_to_class.items()}

    # 1. SPECIES_UNCERTAIN (flat logits -> high entropy, zero margin)
    r_unc_sp = pipeline_no_models._evaluate_decisions(
        validation_info=val_ok,
        detection_meta=det_na,
        t1_logits=torch.zeros(68),
        t2_logit=2.0,
        t3_logits=torch.zeros(50),
    )
    assert r_unc_sp.result_state == TerminalResultState.SPECIES_UNCERTAIN
    assert r_unc_sp.disease is None
    assert r_unc_sp.condition is not None

    # 2. OUT_OF_PATHOLOGY_SCOPE (Coffee + bamboo + adenium in top-3 -> all non-pathology)
    t1_coffee = torch.full((68,), -5.0)
    t1_coffee[c2i_t1["Coffee (Coffea)"]] = 6.0
    t1_coffee[c2i_t1["Bamboo"]] = 1.0
    t1_coffee[c2i_t1["Adenium"]] = 0.5
    r_oos = pipeline_no_models._evaluate_decisions(
        validation_info=val_ok,
        detection_meta=det_na,
        t1_logits=t1_coffee,
        t2_logit=3.0,
        t3_logits=torch.zeros(50),
    )
    assert r_oos.result_state == TerminalResultState.OUT_OF_PATHOLOGY_SCOPE
    assert r_oos.plant.label == "Coffee (Coffea)"
    assert r_oos.condition is not None
    assert r_oos.care_recommendation is not None

    # 3. HEALTHY (Tomato + strongly negative condition logit)
    t1_tomato = torch.full((68,), -5.0)
    t1_tomato[c2i_t1["Tomato (Solanum lycopersicum)"]] = 6.0
    t3_healthy = torch.full((50,), -3.0)
    t3_healthy[c2i_t3["None (Healthy)"]] = 5.0
    r_hlth = pipeline_no_models._evaluate_decisions(
        validation_info=val_ok,
        detection_meta=det_na,
        t1_logits=t1_tomato,
        t2_logit=-4.0,
        t3_logits=t3_healthy,
    )
    assert r_hlth.result_state == TerminalResultState.HEALTHY
    assert r_hlth.condition.label == "Healthy"

    # 4. DISEASE_INDICATION (Tomato + Unhealthy + Early Blight)
    t3_eb = torch.full((50,), -4.0)
    t3_eb[c2i_t3["Early Blight (Alternaria solani)"]] = 5.5
    r_dis = pipeline_no_models._evaluate_decisions(
        validation_info=val_ok,
        detection_meta=det_na,
        t1_logits=t1_tomato,
        t2_logit=5.0,
        t3_logits=t3_eb,
    )
    assert r_dis.result_state == TerminalResultState.DISEASE_INDICATION
    assert r_dis.disease.label == "Early Blight (Alternaria solani)"
    assert len(r_dis.care_recommendation.care_actions) >= 2
    assert len(r_dis.care_recommendation.source_refs) >= 1

    # 5. UNCERTAIN_DISEASE when top class has reliability_tier == low_abstain_recommended
    t1_aloe = torch.full((68,), -5.0)
    t1_aloe[c2i_t1["Aloe Vera (Aloe barbadensis)"]] = 6.0
    t3_low_rel = torch.full((50,), -5.0)
    t3_low_rel[c2i_t3["Mineral Deficiency (Chlorosis)"]] = 6.0
    r_abstain = pipeline_no_models._evaluate_decisions(
        validation_info=val_ok,
        detection_meta=det_na,
        t1_logits=t1_aloe,
        t2_logit=5.0,
        t3_logits=t3_low_rel,
    )
    assert r_abstain.result_state == TerminalResultState.UNCERTAIN_DISEASE
    assert r_abstain.disease.label is None


@pytest.mark.skipif(
    not (PROJECT_ROOT / "models/stage8_task1_full_efficientnet_b0_best.pt").is_file(),
    reason="Local trained checkpoints not present in models/",
)
def test_end_to_end_real_models_and_dataset():
    pipe = DaunKuInferencePipeline(project_root=PROJECT_ROOT, auto_load_models=True)
    info = pipe.registry.get_model_info()
    assert info["is_loaded"] is True
    assert info["tasks"]["task1_species"]["num_classes"] == 68
    assert info["tasks"]["task3_disease"]["num_classes"] == 50

    dataset_dir = PROJECT_ROOT / "Dataset"
    if not dataset_dir.is_dir():
        pytest.skip("Dataset/ directory not present locally")

    va = pd.read_csv(PROJECT_ROOT / "artifacts/splits/validation_manifest.csv", low_memory=False)

    # Sample 1: Coffee leaf -> OUT_OF_PATHOLOGY_SCOPE + YOLOv8n leaf detection
    coffee_row = va[va["plant_species"] == "Coffee (Coffea)"].iloc[0]
    coffee_path = dataset_dir / str(coffee_row["relative_path"]).replace("\\", "/")
    res_coffee = pipe.predict_path(coffee_path)
    assert res_coffee.status == "success"
    assert res_coffee.result_state == TerminalResultState.OUT_OF_PATHOLOGY_SCOPE
    assert res_coffee.plant.label == "Coffee (Coffea)"
    assert res_coffee.detection.detection_state in {
        DetectionState.DETECTION_SUCCEEDED,
        DetectionState.DETECTION_NOT_AVAILABLE,
    }

    # Sample 2: Tomato Early Blight -> valid JSON serialization
    eb_row = va[
        (va["plant_species"] == "Tomato (Solanum lycopersicum)")
        & (va["disease_or_symptom"] == "Early Blight (Alternaria solani)")
    ].iloc[0]
    eb_path = dataset_dir / str(eb_row["relative_path"]).replace("\\", "/")
    res_eb = pipe.predict_path(eb_path)
    assert res_eb.status == "success"
    assert res_eb.plant.label == "Tomato (Solanum lycopersicum)"
    payload_dict = json.loads(res_eb.model_dump_json())
    assert payload_dict["model_version"] == "0.1.0"
    assert "disclaimer" in payload_dict
