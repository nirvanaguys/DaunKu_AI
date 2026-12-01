# Dokumentasi API Layanan AI (Tahap 12) — DaunKu AI

> **Versi Layanan:** `0.1.0`  
> **Framework:** FastAPI + Uvicorn (`src/daunku_ai/api/app.py`)  
> **Kebijakan Privasi:** Seluruh foto yang diunggah melalui `POST /predict` diproses **sepenuhnya di memori (*in-memory*)** dan **tidak pernah disimpan ke disk**. Tidak ada *secret* atau kredensial yang disimpan di source code.

---

## 1. Cara Menjalankan Server secara Lokal (Windows / PowerShell)

Pastikan keempat file bobot `best.pt` sudah berada di folder `daunku_ai/models/` dan virtual environment `.venv` sudah terpasang:

```powershell
# Jalankan dari root folder daunku_ai/
$env:PYTHONPATH = "src"
.\.venv\Scripts\uvicorn.exe daunku_ai.api.app:app --host 127.0.0.1 --port 8000
```

- **Swagger UI (Dokumentasi Interaktif):** `http://127.0.0.1:8000/docs`
- **OpenAPI JSON:** `http://127.0.0.1:8000/openapi.json`
- **Konfigurasi CORS (opsional):** Atur variabel lingkungan `DAUNKU_CORS_ORIGINS` (mis. `http://localhost:3000,https://daunku.example.com`; default `*` untuk pengembangan lokal).

---

## 2. Daftar Endpoint

### A. `GET /health`
Memeriksa ketersediaan layanan dan status pemuatan model.

**Contoh Respons (`200 OK`):**
```json
{
  "status": "ok",
  "service": "daunku_ai",
  "model_version": "0.1.0",
  "models_loaded": true,
  "device": "cpu"
}
```

---

### B. `GET /model-info`
Mengembalikan metadata ke-4 model terlatih, parameter kalibrasi frozen Stage 8–9, cakupan spesies/penyakit, kebijakan privasi, dan disclaimer visual.

**Contoh Respons (`200 OK`):**
```json
{
  "model_version": "0.1.0",
  "device": "cpu",
  "is_loaded": true,
  "tasks": {
    "task1_species": {
      "architecture": "efficientnet_b0",
      "num_classes": 68,
      "frozen_temperature": 0.60495,
      "checkpoint": "models\\stage8_task1_full_efficientnet_b0_best.pt"
    },
    "task2_condition": {
      "architecture": "mobilenet_v3_small",
      "labels": { "0": "Healthy", "1": "Unhealthy" },
      "frozen_temperature": 1.8559,
      "frozen_unhealthy_threshold": 0.77,
      "checkpoint": "models\\stage8_task2_condition_mobilenetv3_small_best.pt"
    },
    "task3_disease": {
      "architecture": "efficientnet_b0",
      "num_classes": 50,
      "frozen_temperature": 0.71888,
      "checkpoint": "models\\stage8_task3_disease_efficientnet_b0_best.pt"
    },
    "task4a_detection": {
      "architecture": "yolov8n",
      "num_classes": 70,
      "optional_metadata_only": true,
      "checkpoint": "models\\best.pt"
    }
  },
  "scope": {
    "supported_single_species": 68,
    "pathology_supported_species": 20,
    "out_of_pathology_scope_species": 48,
    "supported_disease_classes": 50,
    "terminal_result_states": [
      "INVALID_INPUT",
      "SPECIES_UNCERTAIN",
      "OUT_OF_PATHOLOGY_SCOPE",
      "HEALTHY",
      "UNCERTAIN_DISEASE",
      "DISEASE_INDICATION"
    ]
  },
  "privacy_policy": "Uploaded images are processed in-memory only and are never saved to disk.",
  "disclaimer": "Hasil analisis DaunKu AI merupakan estimasi awal berbasis ciri visual pada foto..."
}
```

---

### C. `POST /predict`
Menerima satu file foto daun/tanaman melalui `multipart/form-data` (field `file`), melakukan validasi, inferensi *single-pass*, *Species-Aware Soft Gating*, dan lookup rekomendasi perawatan dari `configs/care_knowledge_base.yaml`.

**Aturan Validasi Input:**
- **Format / MIME didukung:** `image/jpeg`, `image/png` (`application/octet-stream` diterima hanya jika biner valid JPEG/PNG).
- **Batas ukuran file:** Maksimal **10 MB** (`10.485.760` byte).
- **Batas resolusi gambar:** Minimal `64 × 64 px`, maksimal `8192 × 8192 px`.

**Contoh Request (`curl`):**
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -F "file=@sample_tomato_leaf.jpg;type=image/jpeg"
```

**Kode Status HTTP:**
| HTTP Status | Kondisi | `result_state` |
| :---: | :--- | :--- |
| **`200 OK`** | Input valid & inferensi selesai | `HEALTHY`, `DISEASE_INDICATION`, `UNCERTAIN_DISEASE`, `OUT_OF_PATHOLOGY_SCOPE`, atau `SPECIES_UNCERTAIN` |
| **`413 Content Too Large`** | Ukuran file > 10 MB | `INVALID_INPUT` (`FILE_TOO_LARGE`) |
| **`415 Unsupported Media Type`** | MIME type bukan gambar didukung | `INVALID_INPUT` (`UNSUPPORTED_MIME_TYPE`) |
| **`422 Unprocessable Entity`** | File kosong, rusak, ekstensi salah, atau resolusi di luar batas | `INVALID_INPUT` (`EMPTY_PAYLOAD`, `CORRUPT_OR_INVALID_IMAGE`, `IMAGE_TOO_SMALL`, dll.) |

**Contoh Respons Valid (`200 OK` — Ringkas):**
```json
{
  "status": "success",
  "model_version": "0.1.0",
  "result_state": "DISEASE_INDICATION",
  "recommendation_status": "available_indication_care",
  "validation": { "is_valid": true, "width": 256, "height": 256, "format": "JPEG" },
  "plant": {
    "label": "Tomato (Solanum lycopersicum)",
    "score": 0.998,
    "is_confident": true,
    "pathology_supported": true,
    "care_group": "solanaceous_vegetable",
    "top_candidates": [ ... ]
  },
  "condition": {
    "label": "Unhealthy",
    "prob_unhealthy": 0.985,
    "prob_healthy": 0.015,
    "decision_threshold": 0.77,
    "score": 0.985
  },
  "disease": {
    "label": "Early Blight (Alternaria solani)",
    "display_name_id": "Indikasi Bercak Kering / Early Blight (Alternaria solani)",
    "category": "fungal",
    "score": 0.942,
    "reliability_tier": "high",
    "is_confident": true,
    "gating_applied": "soft_species_prior_top3",
    "top_candidates": [ ... ]
  },
  "detection": {
    "detection_state": "DETECTION_NOT_AVAILABLE",
    "num_boxes": 0,
    "boxes": []
  },
  "care_recommendation": {
    "title_id": "Indikasi Bercak Kering / Early Blight (Alternaria solani)",
    "message_id": "...",
    "visual_symptoms": "...",
    "possible_causes": [ ... ],
    "care_actions": [ ... ],
    "similarity_warning": "...",
    "when_to_escalate": "...",
    "source_refs": ["APS-COMPENDIA", "UC-IPM-VEG", "BALITSA-HORTI"]
  },
  "disclaimer": "Hasil analisis DaunKu AI merupakan estimasi awal berbasis ciri visual pada foto..."
}
```

---

## 3. Pengujian & Catatan Deployment

- **Menjalankan seluruh tes (Inferensi + API):**
  ```powershell
  .\.venv\Scripts\pytest.exe -v tests/
  ```
- **Catatan Deployment (Belum Dideploy):**
  - Saat deploy ke server produksi nanti, batasi `DAUNKU_CORS_ORIGINS` hanya ke domain/origin resmi aplikasi DaunKu, jalankan di balik reverse proxy HTTPS (mis. Nginx/Caddy/Cloud Run), dan gunakan 1–2 worker sesuai kapasitas RAM (4 model CPU memakan ~350–500 MB RAM per worker).
