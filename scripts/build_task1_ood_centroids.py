"""Build Task 1 Feature-Space OOD Centroids & Calibrate Non-Plant Gatekeeper Thresholds.

Runs strictly read-only against Dataset/ using the frozen Stage 8 Task 1 EfficientNet-B0 checkpoint.
Outputs:
  - artifacts/task1_ood_centroids.npz
  - reports/training_experiments/stage15_ood_guard_calibration.json
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import efficientnet_b0

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "Dataset"
TASK1_CKPT = PROJECT_ROOT / "models/stage8_task1_full_efficientnet_b0_best.pt"
TASK1_MAP_PATH = PROJECT_ROOT / "artifacts/splits/task1_pilot/task1_class_mapping.json"
INNER_TRAIN_CSV = PROJECT_ROOT / "artifacts/splits/task1_pilot/task1_inner_train.csv"
VAL_MANIFEST_CSV = PROJECT_ROOT / "artifacts/splits/validation_manifest.csv"

OUT_NPZ = PROJECT_ROOT / "artifacts/task1_ood_centroids.npz"
OUT_JSON = PROJECT_ROOT / "reports/training_experiments/stage15_ood_guard_calibration.json"

MAX_TRAIN_PER_CLASS = 60
MAX_VAL_PER_CLASS = 20
BATCH_SIZE = 64
SEED = 42


def build_eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class PlantPathDataset(Dataset):
    def __init__(self, paths: List[Path], labels: List[int], tfm: transforms.Compose):
        self.paths = paths
        self.labels = labels
        self.tfm = tfm

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as img:
            x = self.tfm(img.convert("RGB"))
        return x, self.labels[idx]


class SyntheticImageDataset(Dataset):
    def __init__(self, images: List[Image.Image], names: List[str], tfm: transforms.Compose):
        self.images = images
        self.names = names
        self.tfm = tfm

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        return self.tfm(self.images[idx].convert("RGB")), self.names[idx]


def generate_synthetic_non_plants(seed: int = SEED) -> Tuple[List[Image.Image], List[str]]:
    """Generate diverse synthetic non-plant images (walls, documents, UI screenshots, noise, shapes)."""
    rng = np.random.default_rng(seed)
    imgs: List[Image.Image] = []
    names: List[str] = []

    # 1. Solid colors (including tricky green, brown, yellow, skin tones, white, black)
    solid_colors = [
        ("solid_green", (40, 140, 50)),
        ("solid_dark_green", (15, 70, 25)),
        ("solid_lime", (120, 200, 60)),
        ("solid_white", (245, 245, 245)),
        ("solid_black", (12, 12, 12)),
        ("solid_gray", (128, 128, 128)),
        ("solid_blue_wall", (70, 120, 190)),
        ("solid_beige_wall", (215, 200, 175)),
        ("solid_skin_tone", (210, 165, 130)),
        ("solid_red", (190, 45, 45)),
    ]
    for name, rgb in solid_colors:
        imgs.append(Image.new("RGB", (320, 320), color=rgb))
        names.append(name)

    # 2. Smooth gradients (walls, sky, screens)
    for idx in range(10):
        c1 = rng.integers(0, 256, size=3)
        c2 = rng.integers(0, 256, size=3)
        arr = np.zeros((320, 320, 3), dtype=np.uint8)
        t = np.linspace(0.0, 1.0, 320)[:, None, None]
        grad = (1.0 - t) * c1[None, None, :] + t * c2[None, None, :]
        if idx % 2 == 1:
            grad = np.transpose(grad, (1, 0, 2))
        arr[:] = np.clip(grad, 0, 255).astype(np.uint8)
        imgs.append(Image.fromarray(arr, mode="RGB"))
        names.append(f"gradient_{idx}")

    # 3. Document / white paper with text-like horizontal lines & tables
    for idx in range(15):
        bg = int(rng.integers(230, 255))
        im = Image.new("RGB", (320, 320), (bg, bg, bg - 2))
        draw = ImageDraw.Draw(im)
        for y in range(20, 300, int(rng.integers(12, 22))):
            x_end = int(rng.integers(100, 300))
            thickness = int(rng.integers(2, 5))
            ink = int(rng.integers(15, 70))
            draw.rectangle([20, y, x_end, y + thickness], fill=(ink, ink, ink))
        if idx % 3 == 0:
            draw.rectangle([15, 15, 305, 305], outline=(40, 40, 40), width=2)
        imgs.append(im)
        names.append(f"document_light_{idx}")

    # 4. Dark-mode UI / code editor screenshots
    for idx in range(15):
        im = Image.new("RGB", (320, 320), (24, 28, 36))
        draw = ImageDraw.Draw(im)
        palette = [(180, 200, 230), (130, 200, 140), (220, 160, 100), (190, 120, 210)]
        for y in range(18, 305, 14):
            indent = int(rng.integers(16, 65))
            w = int(rng.integers(60, 210))
            col = palette[int(rng.integers(0, len(palette)))]
            draw.rectangle([indent, y, min(305, indent + w), y + 4], fill=col)
        imgs.append(im)
        names.append(f"dark_ui_{idx}")

    # 5. Geometric shapes / patterns (checkerboard, tiles, circles, blocks)
    for idx in range(20):
        bg = tuple(int(v) for v in rng.integers(30, 230, size=3))
        im = Image.new("RGB", (320, 320), bg)
        draw = ImageDraw.Draw(im)
        if idx % 4 == 0:
            step = int(rng.integers(20, 48))
            fg = tuple(int(v) for v in rng.integers(20, 240, size=3))
            for r in range(0, 320, step):
                for c in range(0, 320, step):
                    if ((r // step) + (c // step)) % 2 == 0:
                        draw.rectangle([c, r, c + step, r + step], fill=fg)
        else:
            for _ in range(int(rng.integers(4, 15))):
                x0, y0 = int(rng.integers(0, 240)), int(rng.integers(0, 240))
                x1, y1 = x0 + int(rng.integers(25, 120)), y0 + int(rng.integers(25, 120))
                fg = tuple(int(v) for v in rng.integers(0, 255, size=3))
                if idx % 2 == 0:
                    draw.rectangle([x0, y0, x1, y1], fill=fg)
                else:
                    draw.ellipse([x0, y0, x1, y1], fill=fg)
        imgs.append(im)
        names.append(f"geometric_{idx}")

    # 6. Random noise & blurred noise textures
    for idx in range(15):
        if idx % 2 == 0:
            arr = rng.integers(0, 256, size=(320, 320, 3), dtype=np.uint8)
        else:
            mean_rgb = rng.integers(40, 210, size=3)
            arr = np.clip(rng.normal(mean_rgb, 35.0, size=(320, 320, 3)), 0, 255).astype(np.uint8)
        imgs.append(Image.fromarray(arr, mode="RGB"))
        names.append(f"noise_{idx}")

    return imgs, names


def load_task1_model(device: torch.device, num_classes: int) -> nn.Module:
    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    ckpt = torch.load(TASK1_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    return model.to(device).eval()


@torch.no_grad()
def extract_features_and_logits(
    model: nn.Module,
    batch: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    feats = model.avgpool(model.features(batch)).flatten(1)
    logits = model.classifier(feats)
    return feats, logits


def compute_scores(
    feats_np: np.ndarray,
    logits_np: np.ndarray,
    centroids: np.ndarray,
) -> Dict[str, np.ndarray]:
    norms = np.linalg.norm(feats_np, axis=1, keepdims=True)
    feats_unit = feats_np / np.maximum(norms, 1e-12)
    cos_matrix = feats_unit @ centroids.T  # [N, 68]
    max_cos = cos_matrix.max(axis=1)
    raw_max_logit = logits_np.max(axis=1)
    # Positive logsumexp (= -Energy); higher means more in-distribution
    m = logits_np.max(axis=1, keepdims=True)
    neg_energy = (m.squeeze(1) + np.log(np.exp(logits_np - m).sum(axis=1)))
    return {
        "max_cosine_sim": max_cos.astype(np.float64),
        "raw_max_logit": raw_max_logit.astype(np.float64),
        "neg_energy": neg_energy.astype(np.float64),
    }


def summarize_array(arr: np.ndarray) -> Dict[str, float]:
    qs = [1, 2, 3, 5, 10, 25, 50, 75, 90, 95, 99]
    out = {
        "min": round(float(arr.min()), 5),
        "max": round(float(arr.max()), 5),
        "mean": round(float(arr.mean()), 5),
        "std": round(float(arr.std()), 5),
    }
    for q in qs:
        out[f"p{q:02d}"] = round(float(np.percentile(arr, q)), 5)
    return out


def main() -> None:
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device} | PyTorch: {torch.__version__}")

    t1_map = json.loads(TASK1_MAP_PATH.read_text(encoding="utf-8"))
    idx_to_class = {int(k): v for k, v in t1_map["idx_to_class"].items()}
    class_to_idx = {v: k for k, v in idx_to_class.items()}
    num_classes = len(idx_to_class)
    class_names = [idx_to_class[i] for i in range(num_classes)]

    model = load_task1_model(device, num_classes)
    tfm = build_eval_transform()

    # 1. Stratified sample from inner_train to compute 68 class centroids
    tr_df = pd.read_csv(INNER_TRAIN_CSV, low_memory=False)
    tr_samples = (
        tr_df.sample(frac=1.0, random_state=SEED)
        .groupby("class_idx", sort=False)
        .head(MAX_TRAIN_PER_CLASS)
        .reset_index(drop=True)
    )
    tr_paths = [DATASET_DIR / str(p).replace("\\", "/") for p in tr_samples["relative_path"]]
    tr_labels = [int(c) for c in tr_samples["class_idx"]]
    print(f"[STEP 1] Extracting Task 1 embeddings from {len(tr_paths)} inner-train images across {num_classes} classes...")

    tr_loader = DataLoader(PlantPathDataset(tr_paths, tr_labels, tfm), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    sum_feats = np.zeros((num_classes, 1280), dtype=np.float64)
    counts = np.zeros(num_classes, dtype=np.int64)

    for bx, by in tr_loader:
        bx = bx.to(device)
        feats, _ = extract_features_and_logits(model, bx)
        feats_unit = F.normalize(feats.float(), p=2, dim=1).cpu().numpy()
        by_np = by.numpy()
        for fvec, cid in zip(feats_unit, by_np):
            sum_feats[int(cid)] += fvec
            counts[int(cid)] += 1

    centroids = sum_feats / np.maximum(counts[:, None], 1)
    centroids = centroids / np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)
    centroids = centroids.astype(np.float32)
    print(f"[STEP 1] Computed centroids {centroids.shape} in {time.time() - t0:.1f}s (min class count={counts.min()}, max={counts.max()})")

    # 2. Evaluate on Stage 6 Validation plants (all 68 species)
    va_df = pd.read_csv(VAL_MANIFEST_CSV, low_memory=False)
    va_t1 = va_df[va_df["split_species_id"] == "validation"].copy()
    va_t1 = va_t1[va_t1["plant_species"].isin(class_to_idx)].copy()
    va_t1["class_idx"] = va_t1["plant_species"].map(class_to_idx)
    va_samples = (
        va_t1.sample(frac=1.0, random_state=SEED)
        .groupby("class_idx", sort=False)
        .head(MAX_VAL_PER_CLASS)
        .reset_index(drop=True)
    )
    va_paths = [DATASET_DIR / str(p).replace("\\", "/") for p in va_samples["relative_path"]]
    va_labels = [int(c) for c in va_samples["class_idx"]]
    print(f"[STEP 2] Calibrating on {len(va_paths)} Stage 6 Validation plant images...")

    va_loader = DataLoader(PlantPathDataset(va_paths, va_labels, tfm), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    va_feats_list, va_logits_list = [], []
    for bx, _ in va_loader:
        feats, logits = extract_features_and_logits(model, bx.to(device))
        va_feats_list.append(feats.float().cpu().numpy())
        va_logits_list.append(logits.float().cpu().numpy())

    va_feats = np.concatenate(va_feats_list, axis=0)
    va_logits = np.concatenate(va_logits_list, axis=0)
    va_scores = compute_scores(va_feats, va_logits, centroids)

    # 3. Evaluate on Synthetic Non-Plant Suite
    syn_imgs, syn_names = generate_synthetic_non_plants(SEED)
    print(f"[STEP 3] Evaluating on {len(syn_imgs)} synthetic non-plant images...")
    syn_loader = DataLoader(SyntheticImageDataset(syn_imgs, syn_names, tfm), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    syn_feats_list, syn_logits_list = [], []
    for bx, _ in syn_loader:
        feats, logits = extract_features_and_logits(model, bx.to(device))
        syn_feats_list.append(feats.float().cpu().numpy())
        syn_logits_list.append(logits.float().cpu().numpy())

    syn_feats = np.concatenate(syn_feats_list, axis=0)
    syn_logits = np.concatenate(syn_logits_list, axis=0)
    syn_scores = compute_scores(syn_feats, syn_logits, centroids)

    # 4. Select conservative thresholds targeting >= 97.5% Validation Plant Recall
    # Candidate sweep around p01..p03 of Stage 6 Val plants
    cos_thr = round(float(np.percentile(va_scores["max_cosine_sim"], 2.0)), 4)
    logit_thr = round(float(np.percentile(va_scores["raw_max_logit"], 2.0)), 4)
    ne_thr = round(float(np.percentile(va_scores["neg_energy"], 2.0)), 4)

    # Combined OR rule: reject if max_cosine_sim < cos_thr OR raw_max_logit < logit_thr
    val_pass_cos = va_scores["max_cosine_sim"] >= cos_thr
    val_pass_logit = va_scores["raw_max_logit"] >= logit_thr
    val_pass_both = val_pass_cos & val_pass_logit

    syn_rej_cos = syn_scores["max_cosine_sim"] < cos_thr
    syn_rej_logit = syn_scores["raw_max_logit"] < logit_thr
    syn_rej_or = syn_rej_cos | syn_rej_logit

    # Also test a slightly safer margin if combined recall < 0.97
    if float(val_pass_both.mean()) < 0.97:
        cos_thr = round(float(np.percentile(va_scores["max_cosine_sim"], 1.5)), 4)
        logit_thr = round(float(np.percentile(va_scores["raw_max_logit"], 1.5)), 4)
        ne_thr = round(float(np.percentile(va_scores["neg_energy"], 1.5)), 4)
        val_pass_cos = va_scores["max_cosine_sim"] >= cos_thr
        val_pass_logit = va_scores["raw_max_logit"] >= logit_thr
        val_pass_both = val_pass_cos & val_pass_logit
        syn_rej_cos = syn_scores["max_cosine_sim"] < cos_thr
        syn_rej_logit = syn_scores["raw_max_logit"] < logit_thr
        syn_rej_or = syn_rej_cos | syn_rej_logit

    # Check per-species key recall (Potato, Tomato, Rose, Arabian Jasmine, Rubber Tree, Hibiscus, Poinsettia)
    va_samples["max_cosine_sim"] = va_scores["max_cosine_sim"]
    va_samples["raw_max_logit"] = va_scores["raw_max_logit"]
    va_samples["passed"] = val_pass_both
    key_species = [
        "Tomato (Solanum lycopersicum)",
        "Potato (Solanum tuberosum)",
        "Rose (Rosa spp.)",
        "Arabian Jasmine (Jasminum sambac)",
        "Rubber Tree (Hevea brasiliensis)",
        "Hibiscus (Hibiscus rosa-sinensis)",
        "Poinsettia",
        "Coffee (Coffea)",
    ]
    key_species_recall = {}
    for sp in key_species:
        sub = va_samples[va_samples["plant_species"] == sp]
        if len(sub) > 0:
            key_species_recall[sp] = {
                "n": int(len(sub)),
                "recall": round(float(sub["passed"].mean()), 4),
                "min_cos": round(float(sub["max_cosine_sim"].min()), 4),
                "min_logit": round(float(sub["raw_max_logit"].min()), 4),
            }

    syn_passed_examples = [
        {
            "name": syn_names[i],
            "max_cosine_sim": round(float(syn_scores["max_cosine_sim"][i]), 4),
            "raw_max_logit": round(float(syn_scores["raw_max_logit"][i]), 4),
        }
        for i in range(len(syn_names))
        if not syn_rej_or[i]
    ]

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        class_centroids=centroids,
        class_names=np.array(class_names, dtype=object),
        class_counts=counts,
        recommended_min_max_cosine_sim=np.array([cos_thr], dtype=np.float32),
        recommended_min_raw_max_logit=np.array([logit_thr], dtype=np.float32),
        recommended_min_neg_energy=np.array([ne_thr], dtype=np.float32),
    )

    report = {
        "stage": "stage15_option_a_feature_ood_guard",
        "model_checkpoint": str(TASK1_CKPT.relative_to(PROJECT_ROOT)),
        "centroids_artifact": str(OUT_NPZ.relative_to(PROJECT_ROOT)),
        "train_samples_used": int(len(tr_paths)),
        "val_plant_samples_used": int(len(va_paths)),
        "synthetic_non_plant_samples": int(len(syn_imgs)),
        "val_plant_distributions": {k: summarize_array(v) for k, v in va_scores.items()},
        "synthetic_non_plant_distributions": {k: summarize_array(v) for k, v in syn_scores.items()},
        "calibrated_thresholds": {
            "min_max_cosine_sim": cos_thr,
            "min_raw_max_logit": logit_thr,
            "min_neg_energy": ne_thr,
        },
        "calibration_metrics": {
            "val_plant_recall_cosine_only": round(float(val_pass_cos.mean()), 4),
            "val_plant_recall_logit_only": round(float(val_pass_logit.mean()), 4),
            "val_plant_recall_combined": round(float(val_pass_both.mean()), 4),
            "synthetic_non_plant_rejection_cosine_only": round(float(syn_rej_cos.mean()), 4),
            "synthetic_non_plant_rejection_logit_only": round(float(syn_rej_logit.mean()), 4),
            "synthetic_non_plant_rejection_combined": round(float(syn_rej_or.mean()), 4),
        },
        "key_species_val_recall": key_species_recall,
        "synthetic_non_plants_not_rejected": syn_passed_examples,
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== CALIBRATION SUMMARY ===")
    print(json.dumps(report["calibrated_thresholds"], indent=2))
    print(json.dumps(report["calibration_metrics"], indent=2))
    print(f"Saved centroids -> {OUT_NPZ} ({OUT_NPZ.stat().st_size / 1024:.1f} KB)")
    print(f"Saved report    -> {OUT_JSON}")


if __name__ == "__main__":
    main()
