"""Model registry & checkpoint loader for DaunKu AI (Task 1, Task 2, Task 3, & optional Task 4A)."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, mobilenet_v3_small

logger = logging.getLogger(__name__)


def _resolve_checkpoint(project_root: Path, candidates: Iterable[str]) -> Optional[Path]:
    for rel in candidates:
        p = project_root / rel
        if p.is_file():
            return p
    return None


class ModelRegistry:
    """Loads and holds frozen Stage 8 models for single-pass inference."""

    def __init__(self, project_root: Path, config: Dict[str, Any]):
        self.project_root = Path(project_root)
        self.config = config

        req_dev = str(config["pipeline"].get("device", "auto")).lower()
        if req_dev == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(req_dev)

        self.task1_model: Optional[nn.Module] = None
        self.task2_model: Optional[nn.Module] = None
        self.task3_model: Optional[nn.Module] = None
        self.task4a_detector: Optional[Any] = None
        self.coco_veto_detector: Optional[Any] = None
        self.task1_ood_centroids: Optional[np.ndarray] = None

        self.task1_idx_to_class: Dict[int, str] = {}
        self.task3_idx_to_class: Dict[int, str] = {}
        self.task4a_idx_to_class: Dict[int, str] = {}

        self.loaded_checkpoints: Dict[str, Optional[str]] = {
            "task1_species": None,
            "task2_condition": None,
            "task3_disease": None,
            "task4a_detection": None,
            "coco_non_plant_veto": None,
            "task1_ood_centroids": None,
        }
        self._is_loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    def load_all(self) -> None:
        models_cfg = self.config["models"]

        # 1. Class mappings
        t1_map = json.loads((self.project_root / models_cfg["task1_species"]["class_mapping_path"]).read_text(encoding="utf-8"))
        self.task1_idx_to_class = {int(k): v for k, v in t1_map["idx_to_class"].items()}

        t3_map = json.loads((self.project_root / models_cfg["task3_disease"]["class_mapping_path"]).read_text(encoding="utf-8"))
        self.task3_idx_to_class = {int(k): v for k, v in t3_map["idx_to_class"].items()}

        t4_map = json.loads((self.project_root / models_cfg["task4a_detection"]["class_mapping_path"]).read_text(encoding="utf-8"))
        self.task4a_idx_to_class = {int(k): v for k, v in t4_map["idx_to_class"].items()}

        # 2. Task 1 — EfficientNet-B0 (68 single-species)
        t1_ckpt = _resolve_checkpoint(self.project_root, models_cfg["task1_species"]["checkpoint_candidates"])
        if t1_ckpt is None:
            raise FileNotFoundError(f"Checkpoint Task 1 tidak ditemukan di {models_cfg['task1_species']['checkpoint_candidates']}")
        m1 = efficientnet_b0(weights=None)
        m1.classifier[1] = nn.Linear(m1.classifier[1].in_features, int(models_cfg["task1_species"]["num_classes"]))
        s1 = torch.load(t1_ckpt, map_location=self.device, weights_only=False)
        m1.load_state_dict(s1["model_state_dict"] if "model_state_dict" in s1 else s1)
        self.task1_model = m1.to(self.device).eval()
        self.loaded_checkpoints["task1_species"] = str(t1_ckpt.relative_to(self.project_root))

        # 3. Task 2 — MobileNetV3-Small (Healthy=0 vs Unhealthy=1)
        t2_ckpt = _resolve_checkpoint(self.project_root, models_cfg["task2_condition"]["checkpoint_candidates"])
        if t2_ckpt is None:
            raise FileNotFoundError(f"Checkpoint Task 2 tidak ditemukan di {models_cfg['task2_condition']['checkpoint_candidates']}")
        m2 = mobilenet_v3_small(weights=None)
        m2.classifier[3] = nn.Linear(m2.classifier[3].in_features, 1)
        s2 = torch.load(t2_ckpt, map_location=self.device, weights_only=False)
        m2.load_state_dict(s2["model_state_dict"] if "model_state_dict" in s2 else s2)
        self.task2_model = m2.to(self.device).eval()
        self.loaded_checkpoints["task2_condition"] = str(t2_ckpt.relative_to(self.project_root))

        # 4. Task 3 — EfficientNet-B0 (50 disease/symptom classes)
        t3_ckpt = _resolve_checkpoint(self.project_root, models_cfg["task3_disease"]["checkpoint_candidates"])
        if t3_ckpt is None:
            raise FileNotFoundError(f"Checkpoint Task 3 tidak ditemukan di {models_cfg['task3_disease']['checkpoint_candidates']}")
        m3 = efficientnet_b0(weights=None)
        m3.classifier[1] = nn.Linear(m3.classifier[1].in_features, int(models_cfg["task3_disease"]["num_classes"]))
        s3 = torch.load(t3_ckpt, map_location=self.device, weights_only=False)
        m3.load_state_dict(s3["model_state_dict"] if "model_state_dict" in s3 else s3)
        self.task3_model = m3.to(self.device).eval()
        self.loaded_checkpoints["task3_disease"] = str(t3_ckpt.relative_to(self.project_root))

        # 5. Optional Task 4A — YOLOv8n (70 verified atomic classes)
        if bool(self.config["pipeline"].get("enable_optional_detector", True)):
            t4_ckpt = _resolve_checkpoint(self.project_root, models_cfg["task4a_detection"]["checkpoint_candidates"])
            if t4_ckpt is not None:
                try:
                    from ultralytics import YOLO
                    self.task4a_detector = YOLO(str(t4_ckpt))
                    self.loaded_checkpoints["task4a_detection"] = str(t4_ckpt.relative_to(self.project_root))
                except Exception as exc:
                    logger.warning("Gagal memuat detektor opsional YOLOv8n (%s); fallback ke DETECTION_NOT_AVAILABLE.", exc)
                    self.task4a_detector = None
            else:
                logger.warning("Checkpoint detektor opsional Task 4A tidak ditemukan; fallback ke DETECTION_NOT_AVAILABLE.")

        # 6. Non-Plant Gatekeeper (Layer 1: COCO YOLOv8n Veto + Layer 2: Task 1 OOD Centroids)
        gk_cfg = self.config.get("non_plant_gatekeeper", {})
        if bool(gk_cfg.get("enabled", False)):
            coco_cfg = gk_cfg.get("coco_veto", {})
            if bool(coco_cfg.get("enabled", True)):
                coco_ckpt = _resolve_checkpoint(self.project_root, coco_cfg.get("checkpoint_candidates", []))
                if coco_ckpt is not None:
                    try:
                        from ultralytics import YOLO
                        self.coco_veto_detector = YOLO(str(coco_ckpt))
                        self.loaded_checkpoints["coco_non_plant_veto"] = str(coco_ckpt.relative_to(self.project_root))
                    except Exception as exc:
                        logger.warning("Gagal memuat detektor COCO veto (%s); Layer 1 non-plant veto dilewati.", exc)
                        self.coco_veto_detector = None
                else:
                    logger.warning(
                        "Checkpoint COCO veto tidak ditemukan di %s; Layer 1 non-plant veto dilewati.",
                        coco_cfg.get("checkpoint_candidates", []),
                    )

            ood_cfg = gk_cfg.get("feature_ood", {})
            if bool(ood_cfg.get("enabled", True)):
                centroids_rel = ood_cfg.get("centroids_path")
                if centroids_rel:
                    c_path = self.project_root / centroids_rel
                    if c_path.is_file():
                        try:
                            data = np.load(c_path, allow_pickle=True)
                            centroids = np.asarray(data["class_centroids"], dtype=np.float32)
                            norms = np.linalg.norm(centroids, axis=1, keepdims=True)
                            self.task1_ood_centroids = centroids / np.maximum(norms, 1e-12)
                            self.loaded_checkpoints["task1_ood_centroids"] = str(c_path.relative_to(self.project_root))
                        except Exception as exc:
                            logger.warning("Gagal memuat centroids OOD Task 1 (%s); Layer 2 cosine OOD dilewati.", exc)
                            self.task1_ood_centroids = None
                    else:
                        logger.warning("File centroids OOD Task 1 tidak ditemukan di %s.", centroids_rel)

        self._is_loaded = True

    def extract_task1_features_and_logits(self, batch_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single forward pass on Task 1 EfficientNet-B0 returning (penultimate_1280, logits_68)."""
        if self.task1_model is None:
            raise RuntimeError("Task 1 model belum dimuat.")
        feats = self.task1_model.avgpool(self.task1_model.features(batch_tensor)).flatten(1)
        logits = self.task1_model.classifier(feats)
        return feats, logits

    def get_model_info(self) -> Dict[str, Any]:
        models_cfg = self.config["models"]
        return {
            "model_version": str(self.config["pipeline"]["model_version"]),
            "device": str(self.device),
            "is_loaded": self._is_loaded,
            "tasks": {
                "task1_species": {
                    "architecture": models_cfg["task1_species"]["architecture"],
                    "num_classes": int(models_cfg["task1_species"]["num_classes"]),
                    "frozen_temperature": float(models_cfg["task1_species"]["frozen_temperature"]),
                    "checkpoint": self.loaded_checkpoints["task1_species"],
                },
                "task2_condition": {
                    "architecture": models_cfg["task2_condition"]["architecture"],
                    "labels": {"0": "Healthy", "1": "Unhealthy"},
                    "frozen_temperature": float(models_cfg["task2_condition"]["frozen_temperature"]),
                    "frozen_unhealthy_threshold": float(models_cfg["task2_condition"]["frozen_unhealthy_threshold"]),
                    "checkpoint": self.loaded_checkpoints["task2_condition"],
                },
                "task3_disease": {
                    "architecture": models_cfg["task3_disease"]["architecture"],
                    "num_classes": int(models_cfg["task3_disease"]["num_classes"]),
                    "frozen_temperature": float(models_cfg["task3_disease"]["frozen_temperature"]),
                    "checkpoint": self.loaded_checkpoints["task3_disease"],
                },
                "task4a_detection": {
                    "architecture": models_cfg["task4a_detection"]["architecture"],
                    "num_classes": int(models_cfg["task4a_detection"]["num_classes"]),
                    "optional_metadata_only": True,
                    "checkpoint": self.loaded_checkpoints["task4a_detection"],
                },
                "non_plant_gatekeeper": {
                    "enabled": bool(self.config.get("non_plant_gatekeeper", {}).get("enabled", False)),
                    "coco_veto_checkpoint": self.loaded_checkpoints["coco_non_plant_veto"],
                    "task1_ood_centroids": self.loaded_checkpoints["task1_ood_centroids"],
                },
            },
        }
