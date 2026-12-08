"""End-to-end inference pipeline for DaunKu AI (Stage 11)."""

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import yaml
from PIL import Image

from ..models.registry import ModelRegistry
from .preprocessing import build_eval_transform, preprocess_single_image
from .schemas import (
    BoundingBoxItem,
    CandidateScore,
    CareRecommendationPayload,
    ConditionPrediction,
    DetectionMetadata,
    DetectionState,
    DiseasePrediction,
    GatekeeperMetadata,
    InferenceResponse,
    InputValidationInfo,
    PlantPrediction,
    TerminalResultState,
)
from .validator import validate_image_bytes

logger = logging.getLogger(__name__)


def _distribution_stats(probs: np.ndarray) -> Tuple[int, float, float, float]:
    """Returns (top1_idx, top1_prob, normalized_entropy, top1_top2_margin)."""
    sorted_idx = np.argsort(probs)[::-1]
    top1_idx = int(sorted_idx[0])
    top1_prob = float(probs[top1_idx])
    top2_prob = float(probs[sorted_idx[1]]) if len(sorted_idx) > 1 else 0.0
    margin = max(0.0, top1_prob - top2_prob)

    clipped = np.clip(probs, 1e-12, 1.0)
    entropy = float(-np.sum(probs * np.log(clipped)))
    max_ent = math.log(len(probs)) if len(probs) > 1 else 1.0
    norm_entropy = float(np.clip(entropy / max_ent, 0.0, 1.0))
    return top1_idx, top1_prob, norm_entropy, margin


class DaunKuInferencePipeline:
    """Single-pass calibrated inference pipeline with Species-Aware Gating and Care KB lookup."""

    def __init__(
        self,
        project_root: Optional[Path] = None,
        config_rel_path: str = "configs/inference_config.yaml",
        registry: Optional[ModelRegistry] = None,
        auto_load_models: bool = True,
    ):
        if project_root is None:
            project_root = Path(__file__).resolve().parents[3]
        self.project_root = Path(project_root)

        cfg_path = self.project_root / config_rel_path
        self.config: Dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

        kb_path = self.project_root / self.config["knowledge_base"]["path"]
        self.kb: Dict[str, Any] = yaml.safe_load(kb_path.read_text(encoding="utf-8"))

        prep_cfg = self.config["preprocessing"]
        self.eval_transform = build_eval_transform(
            resize_short_side=int(prep_cfg["resize_short_side"]),
            center_crop_size=int(prep_cfg["center_crop_size"]),
            mean=prep_cfg["imagenet_mean"],
            std=prep_cfg["imagenet_std"],
        )

        self.registry = registry if registry is not None else ModelRegistry(self.project_root, self.config)
        if auto_load_models and not self.registry.is_loaded:
            self.registry.load_all()

    @property
    def model_version(self) -> str:
        return str(self.config["pipeline"]["model_version"])

    @property
    def disclaimer(self) -> str:
        return str(self.kb["global_disclaimer_id"])

    def predict_path(self, image_path: Path | str) -> InferenceResponse:
        p = Path(image_path)
        if not p.is_file():
            return self._build_invalid_response(
                error_code="FILE_NOT_FOUND",
                error_message=f"File gambar tidak ditemukan: {p.name}",
            )
        return self.predict_bytes(p.read_bytes(), filename=p.name)

    def predict_bytes(self, raw_bytes: bytes, filename: Optional[str] = None) -> InferenceResponse:
        val_cfg = self.config["input_validation"]
        val_out = validate_image_bytes(
            raw_bytes=raw_bytes,
            filename=filename,
            allowed_formats=val_cfg["allowed_formats"],
            allowed_extensions=val_cfg["allowed_extensions"],
            max_file_size_bytes=int(val_cfg["max_file_size_bytes"]),
            min_dimension_px=int(val_cfg["min_dimension_px"]),
            max_dimension_px=int(val_cfg["max_dimension_px"]),
        )

        if not val_out.is_valid or val_out.image_rgb is None:
            # Aturan wajib: INVALID_INPUT berhenti seketika, tidak ke model & tidak ke Knowledge Base
            return self._build_invalid_response(
                error_code=val_out.error_code or "INVALID_INPUT",
                error_message=val_out.error_message or "Input gambar tidak valid.",
                width=val_out.width,
                height=val_out.height,
                fmt=val_out.format_name,
            )

        if not self.registry.is_loaded:
            self.registry.load_all()

        img_rgb = val_out.image_rgb
        validation_info = InputValidationInfo(
            is_valid=True,
            width=val_out.width,
            height=val_out.height,
            format=val_out.format_name,
        )

        # 1. Single-pass Full-Image Preprocessing & Task 1 Feature/Logit Extraction
        batch_tensor = preprocess_single_image(img_rgb, self.eval_transform).to(self.registry.device)
        with torch.no_grad():
            t1_feats, t1_logits_batch = self.registry.extract_task1_features_and_logits(batch_tensor)
            t1_feats_vec = t1_feats.squeeze(0).float().cpu().numpy()
            t1_logits = t1_logits_batch.squeeze(0).float().cpu()

        # 2. Two-Layer Non-Plant / Leaf Gatekeeper (COCO Non-Plant Veto + Task 1 Feature-Space OOD Guard)
        gatekeeper_meta = self._run_non_plant_gatekeeper(
            img_rgb=img_rgb,
            t1_feats_vec=t1_feats_vec,
            t1_logits=t1_logits,
        )
        if not gatekeeper_meta.is_plant_passed:
            return self._build_not_a_plant_response(
                validation_info=validation_info,
                gatekeeper_meta=gatekeeper_meta,
            )

        # 3. Optional Object Detection (Metadata only — never blocks or re-triggers classifiers)
        detection_meta = self._run_optional_detection(img_rgb)

        # 4. Task 2 Condition & Task 3 Disease/Symptom Inference
        with torch.no_grad():
            t2_logit = float(self.registry.task2_model(batch_tensor).squeeze().float().cpu().item())
            t3_logits = self.registry.task3_model(batch_tensor).squeeze(0).float().cpu()

        return self._evaluate_decisions(
            validation_info=validation_info,
            detection_meta=detection_meta,
            t1_logits=t1_logits,
            t2_logit=t2_logit,
            t3_logits=t3_logits,
            gatekeeper_meta=gatekeeper_meta,
        )

    def _build_invalid_response(
        self,
        error_code: str,
        error_message: str,
        width: Optional[int] = None,
        height: Optional[int] = None,
        fmt: Optional[str] = None,
    ) -> InferenceResponse:
        return InferenceResponse(
            status="error",
            model_version=self.model_version,
            result_state=TerminalResultState.INVALID_INPUT,
            recommendation_status="not_applicable",
            validation=InputValidationInfo(
                is_valid=False,
                error_code=error_code,
                error_message=error_message,
                width=width,
                height=height,
                format=fmt,
            ),
            detection=DetectionMetadata(detection_state=DetectionState.DETECTION_SKIPPED),
            care_recommendation=None,
            disclaimer=self.disclaimer,
        )

    def _build_not_a_plant_response(
        self,
        validation_info: InputValidationInfo,
        gatekeeper_meta: GatekeeperMetadata,
    ) -> InferenceResponse:
        tpl = self.kb["terminal_state_responses"]["NOT_A_PLANT"]
        return InferenceResponse(
            status="success",
            model_version=self.model_version,
            result_state=TerminalResultState.NOT_A_PLANT,
            recommendation_status=tpl["recommendation_status"],
            validation=validation_info,
            gatekeeper=gatekeeper_meta,
            plant=None,
            condition=None,
            disease=None,
            detection=DetectionMetadata(detection_state=DetectionState.DETECTION_SKIPPED),
            care_recommendation=CareRecommendationPayload(
                title_id=tpl["title_id"],
                message_id=tpl["message_id"],
                care_actions=list(tpl["general_steps"]),
            ),
            disclaimer=self.disclaimer,
        )

    def _evaluate_gatekeeper_signals(
        self,
        max_cosine_sim: Optional[float],
        raw_max_logit: float,
        coco_detected_objects: List[str],
        has_potted_plant: bool,
        top_non_plant_conf: Optional[float],
        top_non_plant_area_ratio: Optional[float],
    ) -> GatekeeperMetadata:
        """Pure deterministic evaluation of Layer 1 (COCO Veto) + Layer 2 (Feature-Space OOD)."""
        gk_cfg = self.config.get("non_plant_gatekeeper", {})
        if not bool(gk_cfg.get("enabled", False)):
            return GatekeeperMetadata(
                is_plant_passed=True,
                decision_source="disabled",
                max_cosine_sim=round(max_cosine_sim, 5) if max_cosine_sim is not None else None,
                raw_max_logit=round(raw_max_logit, 5),
                coco_detected_objects=coco_detected_objects,
                coco_top_non_plant_conf=round(top_non_plant_conf, 5) if top_non_plant_conf is not None else None,
                coco_top_non_plant_area_ratio=(
                    round(top_non_plant_area_ratio, 5) if top_non_plant_area_ratio is not None else None
                ),
            )

        coco_cfg = gk_cfg.get("coco_veto", {})
        ood_cfg = gk_cfg.get("feature_ood", {})

        cos_round = round(max_cosine_sim, 5) if max_cosine_sim is not None else None
        logit_round = round(raw_max_logit, 5)
        conf_round = round(top_non_plant_conf, 5) if top_non_plant_conf is not None else None
        area_round = round(top_non_plant_area_ratio, 5) if top_non_plant_area_ratio is not None else None

        # --- Layer 1: COCO Non-Plant Veto ---
        if bool(coco_cfg.get("enabled", True)) and not has_potted_plant and top_non_plant_conf is not None:
            area_val = top_non_plant_area_ratio or 0.0
            strong_conf = float(coco_cfg.get("strong_veto_min_conf", 0.55))
            strong_area = float(coco_cfg.get("strong_veto_min_area_ratio", 0.20))
            mod_conf = float(coco_cfg.get("veto_min_conf", 0.35))
            mod_area = float(coco_cfg.get("veto_min_area_ratio", 0.10))

            strong_ov_cos = float(coco_cfg.get("strong_plant_override_min_cosine", 0.82))
            strong_ov_logit = float(coco_cfg.get("strong_plant_override_min_logit", 4.90))
            mod_ov_cos = float(coco_cfg.get("moderate_plant_override_min_cosine", 0.72))
            mod_ov_logit = float(coco_cfg.get("moderate_plant_override_min_logit", 4.50))

            has_strong_plant_override = (
                max_cosine_sim is not None
                and max_cosine_sim >= strong_ov_cos
                and raw_max_logit >= strong_ov_logit
            )
            has_moderate_plant_override = (
                max_cosine_sim is not None
                and max_cosine_sim >= mod_ov_cos
                and raw_max_logit >= mod_ov_logit
            )

            if top_non_plant_conf >= strong_conf and area_val >= strong_area and not has_strong_plant_override:
                return GatekeeperMetadata(
                    is_plant_passed=False,
                    decision_source="coco_non_plant_veto",
                    reason_code="COCO_DOMINANT_NON_PLANT_DETECTED",
                    max_cosine_sim=cos_round,
                    raw_max_logit=logit_round,
                    coco_detected_objects=coco_detected_objects,
                    coco_top_non_plant_conf=conf_round,
                    coco_top_non_plant_area_ratio=area_round,
                )

            if top_non_plant_conf >= mod_conf and area_val >= mod_area and not has_moderate_plant_override:
                return GatekeeperMetadata(
                    is_plant_passed=False,
                    decision_source="coco_non_plant_veto",
                    reason_code="COCO_NON_PLANT_WITH_WEAK_PLANT_SIGNAL",
                    max_cosine_sim=cos_round,
                    raw_max_logit=logit_round,
                    coco_detected_objects=coco_detected_objects,
                    coco_top_non_plant_conf=conf_round,
                    coco_top_non_plant_area_ratio=area_round,
                )

        # --- Layer 2: Task 1 Feature-Space OOD Guard ---
        if bool(ood_cfg.get("enabled", True)):
            min_cos = float(ood_cfg.get("min_max_cosine_sim", 0.5044))
            min_logit = float(ood_cfg.get("min_raw_max_logit", 3.6373))

            # Jika COCO secara eksplisit mendeteksi 'potted plant' (tanaman utuh dalam pot),
            # longgarkan ambang OOD karena Task 1 dilatih terutama pada close-up helai daun.
            if has_potted_plant:
                min_cos = min(min_cos, 0.38)
                min_logit = min(min_logit, 2.50)

            if max_cosine_sim is not None and max_cosine_sim < min_cos:
                return GatekeeperMetadata(
                    is_plant_passed=False,
                    decision_source="feature_ood_guard",
                    reason_code="LOW_FEATURE_COSINE_SIMILARITY",
                    max_cosine_sim=cos_round,
                    raw_max_logit=logit_round,
                    coco_detected_objects=coco_detected_objects,
                    coco_top_non_plant_conf=conf_round,
                    coco_top_non_plant_area_ratio=area_round,
                )

            if raw_max_logit < min_logit:
                return GatekeeperMetadata(
                    is_plant_passed=False,
                    decision_source="feature_ood_guard",
                    reason_code="LOW_RAW_MAX_LOGIT",
                    max_cosine_sim=cos_round,
                    raw_max_logit=logit_round,
                    coco_detected_objects=coco_detected_objects,
                    coco_top_non_plant_conf=conf_round,
                    coco_top_non_plant_area_ratio=area_round,
                )

        return GatekeeperMetadata(
            is_plant_passed=True,
            decision_source="passed",
            reason_code=None,
            max_cosine_sim=cos_round,
            raw_max_logit=logit_round,
            coco_detected_objects=coco_detected_objects,
            coco_top_non_plant_conf=conf_round,
            coco_top_non_plant_area_ratio=area_round,
        )

    def _run_non_plant_gatekeeper(
        self,
        img_rgb: Image.Image,
        t1_feats_vec: np.ndarray,
        t1_logits: torch.Tensor,
    ) -> GatekeeperMetadata:
        gk_cfg = self.config.get("non_plant_gatekeeper", {})
        raw_max_logit = float(t1_logits.max().item())

        max_cosine_sim: Optional[float] = None
        if self.registry.task1_ood_centroids is not None:
            norm = float(np.linalg.norm(t1_feats_vec))
            if norm > 1e-12:
                feat_unit = (t1_feats_vec / norm).astype(np.float32)
                max_cosine_sim = float(np.max(self.registry.task1_ood_centroids @ feat_unit))

        if not bool(gk_cfg.get("enabled", False)):
            return self._evaluate_gatekeeper_signals(
                max_cosine_sim=max_cosine_sim,
                raw_max_logit=raw_max_logit,
                coco_detected_objects=[],
                has_potted_plant=False,
                top_non_plant_conf=None,
                top_non_plant_area_ratio=None,
            )

        coco_detected_objects: List[str] = []
        has_potted_plant = False
        top_non_plant_conf: Optional[float] = None
        top_non_plant_area_ratio: Optional[float] = None

        coco_cfg = gk_cfg.get("coco_veto", {})
        detector = self.registry.coco_veto_detector
        if bool(coco_cfg.get("enabled", True)) and detector is not None:
            plant_classes = {str(c).lower() for c in coco_cfg.get("plant_override_classes", ["potted plant"])}
            raw_veto_classes = coco_cfg.get("veto_classes")
            veto_classes = {str(c).lower() for c in raw_veto_classes} if raw_veto_classes else None
            ignored_classes = {
                str(c).lower() for c in coco_cfg.get("ignored_classes", ["potted plant", "broccoli", "vase"])
            }
            plant_override_conf = float(coco_cfg.get("plant_override_min_conf", 0.30))
            det_conf = float(coco_cfg.get("inference_conf", 0.25))
            imgsz = int(coco_cfg.get("imgsz", 480))
            img_area = float(max(img_rgb.width * img_rgb.height, 1))

            try:
                results = detector.predict(
                    source=img_rgb,
                    imgsz=imgsz,
                    conf=det_conf,
                    device=str(self.registry.device),
                    verbose=False,
                )
                if results and len(results) > 0 and results[0].boxes is not None:
                    names_map = results[0].names or getattr(detector, "names", {})
                    b = results[0].boxes
                    xyxy = b.xyxy.cpu().numpy()
                    confs = b.conf.cpu().numpy()
                    clss = b.cls.cpu().numpy().astype(int)

                    best_rank = -1.0
                    for coords, cf, cid in zip(xyxy, confs, clss):
                        cf_f = float(cf)
                        lbl = str(names_map.get(int(cid), str(cid))).lower()
                        x1, y1, x2, y2 = [float(v) for v in coords.tolist()]
                        area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / img_area

                        if lbl in plant_classes and cf_f >= plant_override_conf:
                            has_potted_plant = True

                        if lbl not in coco_detected_objects:
                            coco_detected_objects.append(lbl)

                        is_veto_target = (lbl in veto_classes) if veto_classes is not None else (lbl not in ignored_classes)
                        if is_veto_target:
                            # Score by confidence * sqrt(area) so prominent non-plant objects rank highest
                            rank = cf_f * math.sqrt(max(area_ratio, 1e-4))
                            if rank > best_rank:
                                best_rank = rank
                                top_non_plant_conf = cf_f
                                top_non_plant_area_ratio = min(1.0, area_ratio)
            except Exception as exc:
                logger.warning("Detektor COCO veto gagal saat inferensi (%s); lanjut ke Layer 2 OOD.", exc)

        return self._evaluate_gatekeeper_signals(
            max_cosine_sim=max_cosine_sim,
            raw_max_logit=raw_max_logit,
            coco_detected_objects=coco_detected_objects,
            has_potted_plant=has_potted_plant,
            top_non_plant_conf=top_non_plant_conf,
            top_non_plant_area_ratio=top_non_plant_area_ratio,
        )

    def _run_optional_detection(self, img_rgb: Image.Image) -> DetectionMetadata:
        if not bool(self.config["pipeline"].get("enable_optional_detector", True)):
            return DetectionMetadata(detection_state=DetectionState.DETECTION_SKIPPED)

        detector = self.registry.task4a_detector
        if detector is None:
            return DetectionMetadata(detection_state=DetectionState.DETECTION_NOT_AVAILABLE)

        det_cfg = self.config["models"]["task4a_detection"]
        min_conf = float(det_cfg["min_det_conf"])
        try:
            results = detector.predict(
                source=img_rgb,
                imgsz=int(det_cfg["imgsz"]),
                conf=min_conf,
                iou=float(det_cfg["iou_nms"]),
                max_det=int(det_cfg["max_det"]),
                device=str(self.registry.device),
                verbose=False,
            )
            boxes_out: List[BoundingBoxItem] = []
            if results and len(results) > 0 and results[0].boxes is not None:
                b = results[0].boxes
                xyxy = b.xyxy.cpu().numpy()
                confs = b.conf.cpu().numpy()
                clss = b.cls.cpu().numpy().astype(int)
                for coords, cf, cid in zip(xyxy, confs, clss):
                    if float(cf) >= min_conf:
                        lbl = self.registry.task4a_idx_to_class.get(int(cid), str(cid))
                        boxes_out.append(
                            BoundingBoxItem(
                                label=lbl,
                                confidence=round(float(cf), 5),
                                bbox_xyxy=[round(float(v), 2) for v in coords.tolist()],
                            )
                        )
            if boxes_out:
                return DetectionMetadata(
                    detection_state=DetectionState.DETECTION_SUCCEEDED,
                    num_boxes=len(boxes_out),
                    boxes=boxes_out,
                )
            return DetectionMetadata(detection_state=DetectionState.DETECTION_NOT_AVAILABLE)
        except Exception as exc:
            logger.warning("Detektor opsional gagal saat inferensi (%s).", exc)
            return DetectionMetadata(detection_state=DetectionState.DETECTION_NOT_AVAILABLE)

    def _evaluate_decisions(
        self,
        validation_info: InputValidationInfo,
        detection_meta: DetectionMetadata,
        t1_logits: torch.Tensor,
        t2_logit: float,
        t3_logits: torch.Tensor,
        gatekeeper_meta: Optional[GatekeeperMetadata] = None,
    ) -> InferenceResponse:
        models_cfg = self.config["models"]
        species_catalog = self.kb["species_catalog"]
        cond_entries = self.kb["condition_entries"]
        term_templates = self.kb["terminal_state_responses"]
        group_profiles = self.kb["care_group_profiles"]

        # --- Task 1: Calibrated Species Distribution ---
        t1_cfg = models_cfg["task1_species"]
        t1_probs = torch.softmax(t1_logits / float(t1_cfg["frozen_temperature"]), dim=0).numpy()
        t1_top1_idx, t1_conf, t1_ent, t1_margin = _distribution_stats(t1_probs)
        t1_top_k = int(t1_cfg.get("top_k", 3))
        t1_top_indices = np.argsort(t1_probs)[::-1][:t1_top_k]

        t1_unc = t1_cfg["uncertainty"]
        species_is_confident = (
            t1_conf >= float(t1_unc["min_confidence"])
            and t1_ent <= float(t1_unc["max_normalized_entropy"])
            and t1_margin >= float(t1_unc["min_top1_top2_margin"])
        )

        t1_candidates: List[CandidateScore] = []
        for idx in t1_top_indices:
            sp_name = self.registry.task1_idx_to_class[int(idx)]
            sp_meta = species_catalog.get(sp_name, {})
            t1_candidates.append(
                CandidateScore(
                    label=sp_name,
                    score=round(float(t1_probs[int(idx)]), 5),
                    pathology_supported=bool(sp_meta.get("pathology_supported", False)),
                )
            )

        top1_species = self.registry.task1_idx_to_class[t1_top1_idx]
        top1_sp_meta = species_catalog.get(top1_species, {})
        plant_pred = PlantPrediction(
            label=top1_species,
            score=round(t1_conf, 5),
            normalized_entropy=round(t1_ent, 5),
            top1_top2_margin=round(t1_margin, 5),
            is_confident=species_is_confident,
            pathology_supported=bool(top1_sp_meta.get("pathology_supported", False)),
            care_group=top1_sp_meta.get("care_group"),
            top_candidates=t1_candidates,
        )

        # --- Task 2: Calibrated Condition ---
        t2_cfg = models_cfg["task2_condition"]
        t2_temp = float(t2_cfg["frozen_temperature"])
        t2_thr = float(t2_cfg["frozen_unhealthy_threshold"])
        prob_unhealthy = float(torch.sigmoid(torch.tensor(t2_logit / t2_temp)).item())
        prob_healthy = 1.0 - prob_unhealthy
        is_unhealthy = prob_unhealthy >= t2_thr
        cond_label = "Unhealthy" if is_unhealthy else "Healthy"
        cond_score = prob_unhealthy if is_unhealthy else prob_healthy

        cond_pred = ConditionPrediction(
            label=cond_label,
            prob_unhealthy=round(prob_unhealthy, 5),
            prob_healthy=round(prob_healthy, 5),
            decision_threshold=t2_thr,
            score=round(cond_score, 5),
        )

        # --- Check 1: SPECIES_UNCERTAIN ---
        if not species_is_confident:
            tpl = term_templates["SPECIES_UNCERTAIN"]
            return InferenceResponse(
                status="success",
                model_version=self.model_version,
                result_state=TerminalResultState.SPECIES_UNCERTAIN,
                recommendation_status=tpl["recommendation_status"],
                validation=validation_info,
                gatekeeper=gatekeeper_meta,
                plant=plant_pred,
                condition=cond_pred,
                disease=None,
                detection=detection_meta,
                care_recommendation=CareRecommendationPayload(
                    title_id=tpl["title_id"],
                    message_id=tpl["message_id"],
                    care_actions=list(tpl["general_steps"]),
                ),
                disclaimer=self.disclaimer,
            )

        # --- Check 2: OUT_OF_PATHOLOGY_SCOPE (evaluate across meaningful Top-k candidates) ---
        min_cand_prob = float(t1_cfg.get("min_candidate_prob_for_scope", 0.05))
        meaningful_candidates = [c for c in t1_candidates if c.score >= min_cand_prob] or t1_candidates[:1]
        in_scope_candidates = [c for c in meaningful_candidates if c.pathology_supported]
        care_grp_key = top1_sp_meta.get("care_group", "tropical_foliage_houseplant")
        care_grp = group_profiles.get(care_grp_key, {})

        if not in_scope_candidates:
            tpl = term_templates["OUT_OF_PATHOLOGY_SCOPE"]
            return InferenceResponse(
                status="success",
                model_version=self.model_version,
                result_state=TerminalResultState.OUT_OF_PATHOLOGY_SCOPE,
                recommendation_status=tpl["recommendation_status"],
                validation=validation_info,
                gatekeeper=gatekeeper_meta,
                plant=plant_pred,
                condition=cond_pred,
                disease=None,
                detection=detection_meta,
                care_recommendation=CareRecommendationPayload(
                    title_id=tpl["title_id"],
                    message_id=tpl["message_id"],
                    care_group_name_id=care_grp.get("group_name_id"),
                    care_actions=list(care_grp.get("general_healthy_care", [])) + list(tpl["general_steps"][1:]),
                    source_refs=list(care_grp.get("source_refs", [])),
                ),
                disclaimer=self.disclaimer,
            )

        # --- Task 3: Species-Aware Soft Gating ---
        t3_cfg = models_cfg["task3_disease"]
        raw_t3_probs = torch.softmax(t3_logits / float(t3_cfg["frozen_temperature"]), dim=0).numpy()

        compatible_diseases: Set[str] = set()
        for c in in_scope_candidates:
            compatible_diseases.update(species_catalog.get(c.label, {}).get("supported_diseases", []))
        # Include Houseplants (Multi-Species) shared symptoms if top1 species is an indoor houseplant in v3i scope
        hp_shared = self.kb.get("multi_species_pathology_scope", {}).get("Houseplants (Multi-Species)", [])
        if top1_sp_meta.get("care_group") in {"succulent_arid", "tropical_foliage_houseplant"}:
            compatible_diseases.update(hp_shared)

        incomp_factor = float(t3_cfg["gating"]["incompatible_prior_factor"])
        prior_vec = np.array(
            [
                1.0 if self.registry.task3_idx_to_class[i] in compatible_diseases else incomp_factor
                for i in range(len(raw_t3_probs))
            ],
            dtype=np.float64,
        )
        gated_probs = raw_t3_probs * prior_vec
        gated_probs = gated_probs / np.maximum(gated_probs.sum(), 1e-12)

        d_top1_idx, d_conf, d_ent, d_margin = _distribution_stats(gated_probs)
        d_top_k = int(t3_cfg.get("top_k", 3))
        d_top_indices = np.argsort(gated_probs)[::-1][:d_top_k]

        d_candidates: List[CandidateScore] = []
        for idx in d_top_indices:
            d_lbl = self.registry.task3_idx_to_class[int(idx)]
            d_meta = cond_entries.get(d_lbl, {})
            d_candidates.append(
                CandidateScore(
                    label=d_lbl,
                    display_name_id=d_meta.get("display_name_id", d_lbl),
                    score=round(float(gated_probs[int(idx)]), 5),
                )
            )

        top_disease_lbl = self.registry.task3_idx_to_class[d_top1_idx]
        top_disease_meta = cond_entries.get(top_disease_lbl, {})
        top_disease_cat = str(top_disease_meta.get("category", "unknown"))
        rel_tier = str(top_disease_meta.get("model_reliability_tier", "moderate"))

        d_unc = t3_cfg["uncertainty"]
        disease_passes_uncertainty = (
            d_conf >= float(d_unc["min_confidence"])
            and d_ent <= float(d_unc["max_normalized_entropy"])
            and d_margin >= float(d_unc["min_top1_top2_margin"])
            and top_disease_lbl in compatible_diseases
            and rel_tier != "low_abstain_recommended"
        )

        # --- Check 3: HEALTHY ---
        strong_pathogen_override = (
            top_disease_cat != "healthy"
            and disease_passes_uncertainty
            and d_conf >= float(d_unc["strong_override_healthy_confidence"])
        )
        if not is_unhealthy and not strong_pathogen_override:
            tpl = term_templates["HEALTHY"]
            healthy_entry = cond_entries.get("None (Healthy)", {})
            return InferenceResponse(
                status="success",
                model_version=self.model_version,
                result_state=TerminalResultState.HEALTHY,
                recommendation_status=tpl["recommendation_status"],
                validation=validation_info,
                gatekeeper=gatekeeper_meta,
                plant=plant_pred,
                condition=cond_pred,
                disease=None,
                detection=detection_meta,
                care_recommendation=CareRecommendationPayload(
                    title_id=tpl["title_id"],
                    message_id=tpl["message_id"],
                    care_group_name_id=care_grp.get("group_name_id"),
                    visual_symptoms=healthy_entry.get("visual_symptoms"),
                    possible_causes=list(healthy_entry.get("possible_causes", [])),
                    care_actions=list(care_grp.get("general_healthy_care", [])),
                    similarity_warning=healthy_entry.get("similarity_warning"),
                    when_to_escalate=healthy_entry.get("when_to_escalate"),
                    source_refs=list(care_grp.get("source_refs", [])),
                ),
                disclaimer=self.disclaimer,
            )

        # --- Check 4: DISEASE_INDICATION vs UNCERTAIN_DISEASE ---
        is_conflict_healthy_label = top_disease_cat == "healthy"
        final_disease_confident = disease_passes_uncertainty and not is_conflict_healthy_label

        disease_pred = DiseasePrediction(
            label=top_disease_lbl if final_disease_confident else None,
            display_name_id=top_disease_meta.get("display_name_id") if final_disease_confident else None,
            category=top_disease_cat if final_disease_confident else None,
            score=round(d_conf, 5),
            normalized_entropy=round(d_ent, 5),
            top1_top2_margin=round(d_margin, 5),
            reliability_tier=rel_tier,
            is_confident=final_disease_confident,
            gating_applied="soft_species_prior_top3",
            top_candidates=d_candidates,
        )

        if final_disease_confident:
            tpl = term_templates["DISEASE_INDICATION"]
            return InferenceResponse(
                status="success",
                model_version=self.model_version,
                result_state=TerminalResultState.DISEASE_INDICATION,
                recommendation_status=tpl["recommendation_status"],
                validation=validation_info,
                gatekeeper=gatekeeper_meta,
                plant=plant_pred,
                condition=cond_pred,
                disease=disease_pred,
                detection=detection_meta,
                care_recommendation=CareRecommendationPayload(
                    title_id=top_disease_meta.get("display_name_id", tpl["title_id"]),
                    message_id=tpl["message_id"],
                    care_group_name_id=care_grp.get("group_name_id"),
                    visual_symptoms=top_disease_meta.get("visual_symptoms"),
                    possible_causes=list(top_disease_meta.get("possible_causes", [])),
                    care_actions=list(top_disease_meta.get("care_actions", [])),
                    similarity_warning=top_disease_meta.get("similarity_warning"),
                    when_to_escalate=top_disease_meta.get("when_to_escalate"),
                    source_refs=list(top_disease_meta.get("source_refs", [])),
                ),
                disclaimer=self.disclaimer,
            )

        tpl = term_templates["UNCERTAIN_DISEASE"]
        return InferenceResponse(
            status="success",
            model_version=self.model_version,
            result_state=TerminalResultState.UNCERTAIN_DISEASE,
            recommendation_status=tpl["recommendation_status"],
            validation=validation_info,
            plant=plant_pred,
            condition=cond_pred,
            disease=disease_pred,
            detection=detection_meta,
            care_recommendation=CareRecommendationPayload(
                title_id=tpl["title_id"],
                message_id=tpl["message_id"],
                care_group_name_id=care_grp.get("group_name_id"),
                care_actions=list(tpl["general_steps"]),
                similarity_warning=(
                    "Kemiripan visual antar-gejala tinggi atau terjadi ketidakpastian/konflik sinyal model; "
                    "diagnosis spesifik ditahan demi keamanan perawatan."
                ),
                source_refs=list(care_grp.get("source_refs", [])),
            ),
            disclaimer=self.disclaimer,
        )
