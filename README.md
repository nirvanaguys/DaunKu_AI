# DaunKu AI — Komponen Kecerdasan Buatan Aplikasi DaunKu

Repositori ini memuat dokumentasi audit dataset, manifest kanonis, pembagian data bebas kebocoran (*group-aware split*), rancangan arsitektur model, eksperimen training 4 model baseline (Stage 8), serta evaluasi resmi pada Locked Test Set & Natural-Background Holdout (Stage 9) untuk komponen **Artificial Intelligence (AI)** pada aplikasi **DaunKu**.

DaunKu adalah aplikasi mobile untuk membantu pengguna merawat tanaman melalui identifikasi tanaman berbasis foto, indikasi kondisi/gejala daun, rekomendasi perawatan berbasis basis pengetahuan (*knowledge base*), dan layanan pendamping berkebun.

---

## 📁 Struktur Repositori (`main`)

```text
daunku_ai/
├── artifacts/                # Inventaris JSON, canonical_manifest.csv, split Stage 6, & inner split Task 1–4A
├── configs/                  # label_mapping.yaml, training Stage 8, care_knowledge_base.yaml, & inference_config.yaml
├── notebooks/                # Notebook Colab GPU Stage 8.1–8.5 & evaluasi resmi Stage 9
├── reports/                  # Laporan audit Stage 0–6.1, arsitektur Stage 7, log Stage 8, evaluasi Stage 9, KB, & API
├── scripts/                  # Skrip Python mandiri untuk audit, pemetaan, splitting, & preparasi
├── src/daunku_ai/            # Paket Python inti: models/, inference/, & api/ (FastAPI)
├── tests/                    # Pengujian otomatis pipeline inferensi & endpoint FastAPI
├── requirements.txt          # Dependensi Python inferensi & API
├── .gitignore                # Pengecualian dataset mentah, virtualenv, dan checkpoint (/models/, *.pt)
├── DaunKu_Analisis_Dataset_dan_Rancangan_AI.md  # Dokumen analisis awal dataset
├── Rencana_Implementasi_AI_DaunKu.md           # Pedoman dan roadmap implementasi bertahap
└── README.md                 # Dokumentasi repositori
```

> **Catatan Pengelolaan Data, Bobot Model, & Branch:**
> - Dataset mentah (~18,75–19,2 GB / 85.022 gambar) dikelola secara lokal pada direktori `Dataset/` dalam kondisi **read-only** dan dikecualikan dari pelacakan Git melalui `.gitignore`.
> - File bobot model terlatih (`best.pt`) disimpan di Google Drive (`MyDrive/DaunKu_AI/`) dan diunduh ke `/models/` lokal saat menjalankan inferensi/API (dikecualikan dari Git melalui `.gitignore`).
> - Branch **`main`** menyimpan seluruh hasil terintegrasi **Stage 0–14 (`COMPLETE`)**.

---

## 📊 Ringkasan Koleksi Dataset (Status Audit Aktual)

Berdasarkan audit rekursif dan validasi biner menggunakan Pillow, seluruh **85.022 gambar** dari **14 folder dataset** berada dalam kondisi valid (**0 file rusak / zero corruption**):

| No | Nama Dataset | Tipe Tugas | Format Anotasi | Total Gambar | Cakupan / Komoditas |
| :-: | :--- | :--- | :--- | :---: | :--- |
| **1** | `goletplant.v5i.tensorflow` | Deteksi Objek | TF CSV Bounding Box | 26.063 | 52 varietas tanaman hias populer |
| **2** | `Leaf Image Dataset for Plant disease Classificatio` | Klasifikasi | Folder per Kelas | 13.905 | 7 tanaman sayuran pekarangan & penyakit |
| **3** | `Arabian Jasmine Leaf Condition Dataset (AJLCD-2025` | Klasifikasi | Folder per Kelas | 6.315 | Bunga Melati (*kondisi kesehatan*) |
| **4** | `Houseplants Image Detection.v1i.tensorflow` | Deteksi Objek | TF CSV Bounding Box | 6.055 | 24 tanaman hias (*subset murni goletplant*) |
| **5** | `A dataset of Yellow Disease in Horticultural Plant` | Deteksi Objek | YOLO Darknet (`.txt`) | 5.095 | Penyakit kuning hortikultura (*provisional*) |
| **6** | `dataset for various disease detection of Rose,Tagetes,Hibiscus` | Klasifikasi | Folder per Kelas | 4.479 | Mawar, Marigold, dan Kembang Sepatu |
| **7** | `Rubber_Leaf_Dataset` | Klasifikasi | Folder per Kelas | 3.481 | Daun Karet (*4 kondisi penyakit*) |
| **8** | `Perfect Data Set` | Klasifikasi | Folder per Kelas | 3.449 | Daun Mawar & Marigold (*subset induk No. 6*) |
| **9** | `Rose And MArigold Leaf Disease 1` | Klasifikasi | Folder per Kelas | 3.449 | *Duplikat persis 100% dari No. 8* |
| **10** | `Klasifikasi Penyakit Daun Kopi.v4i.tensorflow` | Deteksi Objek | TF CSV | 3.216 | Daun Kopi (*anotasi 'leaf'*) |
| **11** | `Plant Classification and Disease.v3i.tensorflow` | Deteksi Objek | TF CSV Bounding Box | 3.184 | 10 tanaman hias + 7 gejala perawatan daun |
| **12** | `Potato Leaf Disease Dataset in Uncontrolled Environment` | Klasifikasi | Folder per Kelas | 3.076 | Daun Kentang (*7 kelas patogen*) |
| **13** | `Tomato leaf diseases` | Klasifikasi | Folder per Kelas | 2.627 | Daun Tomat (*10 kelas penyakit*) |
| **14** | `Plant Classification and Disease.v1i.tensorflow` | Deteksi Objek | TF CSV Bounding Box | 628 | *Subset murni dari v3i* |
| | **TOTAL KESELURUHAN (Mentah)** | | | **85.022** | **Kapasitas Disk: ~19,2 GB** |

---

## 📈 Hasil Evaluasi Resmi 4 Model Baseline (Stage 8 & Stage 9)

Seluruh model dilatih di Google Colab GPU (**Tesla T4**, `SPLIT_SEED = 42`, `EXPERIMENT_SEED = 42`, *zero intra-task leakage* berbasis `meta_component_id`), dikalibrasi pada Stage 6 Validation (`val_cal` / `val_thresh`), lalu dievaluasi **satu kali (*single-pass*)** pada **Locked Test Set** (`reports/stage9_official_evaluation_report.md`):

| Task AI | Model Baseline | Train / Val / Locked Test | Metrik Utama (**Locked Test**) | Metrik Pendukung & Kalibrasi (**Locked Test**) |
| :--- | :--- | :---: | :--- | :--- |
| **1. Plant Species Identification** *(68 single-species)* | `EfficientNet-B0` | 37.408 / 6.068 / **6.047** | **Macro F1 `0.9650`** | Top-1 **`97,60%`**, Top-3 **`99,29%`**, ECE **`0.1601 → 0.0084`** (`T = 0.605`) |
| **2. Plant Condition Classification** *(Healthy vs Unhealthy)* | `MobileNetV3-Small` | 13.109 / 2.799 / **2.841** | **Bal. Acc `96,93%`** *(thr `0.77`)* / **`97,33%`** *(thr `0.50`)* | **ROC-AUC `0.9953`**, PR-AUC `0.9989` / `0.9801`, ECE **`0.0219 → 0.0112`** (`T = 1.856`) |
| **3. Disease / Symptom Diagnosis** *(50 kelas terwakili)* | `EfficientNet-B0` | 13.100 / 2.788 / **2.854** | **Macro F1 `0.8514`** | Top-1 **`92,19%`**, Top-3 **`99,09%`**, Weighted F1 **`0.9195`**, ECE **`0.0592 → 0.0091`** (`T = 0.719`) |
| **4A. Object / Leaf Detection** *(70 kelas atomik, Non-Yellow)* | `YOLOv8n` | 23.791 / 4.251 / **3.933** | **`mAP@0.50:0.95 = 0.4932`** | **`mAP@0.50 = 0.6465`** (`Coffee Leaf` **`0.9059`**, `goletplant 52 cls` **`0.7487`**, `v3i` `0.26–0.36`) |

- **Natural-Background Holdout (`689` foto unik Marigold alami — *Zero-Shot*):** Task 2 mencapai **ROC-AUC `0.9770`**, **Balanced Acc `92,04%`** (thr `0.77`), **Accuracy `92,74%`**. Diagnostik OOD Task 1 mengonfirmasi *closed-set overconfidence* pada spesies di luar 68 kelas (perlu *uncertainty/OOD guard* pada Tahap 11).

> **Catatan Status Implementasi:** Seluruh tahapan roadmap (**Tahap 0–14**) telah selesai: audit data, training & evaluasi resmi 4 model baseline, Care Knowledge Base, Pipeline Inferensi, REST API FastAPI (`6 passed`), integrasi Flutter `daunku_app` (`4 passed`, 0 lint issues), serta Model Card (`reports/model_card.md`).

---

## 🚀 Status Roadmap Pengembangan AI

Mengacu pada dokumen kerja [Rencana_Implementasi_AI_DaunKu.md](./Rencana_Implementasi_AI_DaunKu.md):

* [x] **Tahap 0 — Pemeriksaan Lingkungan:** Verifikasi Windows 11, Python 3.13.9, RAM 16 GB (CPU only), dan strategi training GPU di Google Colab (`reports/environment_audit.md`).
* [x] **Tahap 1 — Inventarisasi Dataset:** Audit 14 dataset, 85.022 file gambar, dan struktur split sumber (`reports/dataset_inventory.md`).
* [x] **Tahap 2 — Audit Label & Anotasi:** Audit kelas dan 944 catatan kualitas anotasi (`reports/label_and_annotation_audit.md`).
* [x] **Tahap 3 & 3.1 — Audit Duplikasi & Kebocoran Data:** Deteksi SHA-256 exact duplicate, perceptual near-duplicate (dHash), validasi visual, dan 1.280 pasangan potential leakage (`reports/duplicate_audit.md`, `reports/stage3_1_final_review.md`).
* [x] **Tahap 4 — Pemeriksaan Kualitas Visual:** Audit resolusi, class imbalance, dan bias latar belakang (`reports/image_quality_audit.md`).
* [x] **Tahap 5 — Pemetaan Label & Manifest Kanonis:** Standarisasi 85.022 baris (`artifacts/canonical_manifest.csv`, `configs/label_mapping.yaml`, `reports/stage5_final_validation.md`).
* [x] **Tahap 6 & 6.1 — Group-Aware Data Splitting & Final Integrity Review:** Pembagian deterministik berbasis `meta_component_id` (`seed = 42`, *zero intra-task leakage*, Locked Test & Holdout terisolasi; `artifacts/splits/`, `reports/stage6_1_final_integrity_review.md`).
* [x] **Tahap 7 — Rekomendasi Arsitektur & Rencana Eksperimen Baseline:** Rancangan arsitektur modular, protokol `inner_val` / `val_cal` / `val_thresh` / `E_test`, dan diagram pipeline (`reports/model_architecture_recommendation.md`, `reports/baseline_experiment_plan.md`, `reports/model_pipeline_diagram.md`, `reports/stage7_final_consistency_review.md`).
* [x] **Tahap 8 — Eksperimen Training (Stage 8.1–8.5 — COMPLETE):**
  * **8.1 Pilot Task 1** (`notebooks/stage8_task1_pilot.ipynb`) — validasi pipeline 3 epoch & identifikasi bottleneck I/O + kelas minoritas.
  * **8.2 Full Task 1** (`notebooks/stage8_task1_full.ipynb`) — `EfficientNet-B0` 68 kelas, *smoothed class weights*, *local pre-resize*, & *Temperature Scaling*.
  * **8.3 Task 2 Condition** (`notebooks/stage8_task2_condition.ipynb`) — `MobileNetV3-Small` biner, weighted BCE, *Temperature Scaling*, & *threshold optimization*.
  * **8.4 Task 3 Disease** (`notebooks/stage8_task3_disease.ipynb`) — `EfficientNet-B0` 50 kelas, *Weighted Focal Loss*, & *Temperature Scaling*.
  * **8.5 Task 4A Detection** (`notebooks/stage8_task4_detection.ipynb`) — `YOLOv8n` 70 kelas atomik terverifikasi (Non-Yellow).
* [x] **Tahap 9 — Evaluasi Resmi Model (`STAGE 9 COMPLETE`):** Evaluasi *single-pass* 4 model frozen pada Locked Test Set & Natural-Background Holdout (`notebooks/stage9_official_test_evaluation.ipynb`, `reports/stage9_official_evaluation_report.md`, `reports/stage9_evaluation/`).
* [x] **Tahap 10 — Basis Pengetahuan Rekomendasi Perawatan (`COMPLETE`):** `configs/care_knowledge_base.yaml` (68 spesies, 50 kondisi/penyakit, 95 pasangan observasi, 6 status terminal) & `reports/care_knowledge_sources.md`.
* [x] **Tahap 11 — Pipeline Inferensi Lokal (`COMPLETE`):** Paket `src/daunku_ai/models/` & `src/daunku_ai/inference/` (*single-pass* preprocessing, kalibrasi frozen, *Species-Aware Soft Gating*, uncertainty guard, & `tests/test_inference_pipeline.py`).
* [x] **Tahap 12 — Layanan REST API FastAPI (`COMPLETE`):** `src/daunku_ai/api/app.py` (`GET /health`, `GET /model-info`, `POST /predict` in-memory only), `reports/api_documentation.md`, & `tests/test_api.py`.
* [x] **Tahap 13 — Integrasi Aplikasi Flutter (`COMPLETE`):** Kontrak integrasi (`reports/flutter_integration_contract.md`), penambahan `AiConfig` & koneksi `POST /predict` di `daunku_app/lib/features/diagnosis/services/diagnosis_service.dart`, serta pengujian unit Flutter (`4/4 passed`, `flutter analyze` 0 issues).
* [x] **Tahap 14 — Dokumentasi Akhir & Serah Terima (`COMPLETE`):** Model Card resmi (`reports/model_card.md`), dokumentasi API (`reports/api_documentation.md`), sumber Knowledge Base (`reports/care_knowledge_sources.md`), & panduan reproduksi di `README.md`.

---

## 🛠️ Menjalankan Layanan API, Pengujian, & Integrasi Flutter

```powershell
# 1. Jalankan seluruh tes otomatis AI (Pipeline Inferensi + API FastAPI)
.\.venv\Scripts\pytest.exe -v tests/

# 2. Jalankan server FastAPI lokal (dokumentasi Swagger di http://127.0.0.1:8000/docs)
$env:PYTHONPATH = "src"
.\.venv\Scripts\uvicorn.exe daunku_ai.api.app:app --host 0.0.0.0 --port 8000

# 3. Jalankan aplikasi Flutter (daunku_app) terhubung ke server AI lokal
#    - Android Emulator (default http://10.0.2.2:8000): flutter run
#    - HP Fisik / Desktop: flutter run --dart-define=DAUNKU_AI_BASE_URL=http://<IP_LAPTOP>:8000
```

Untuk mereproduksi audit integritas dataset atau split secara lokal (read-only terhadap `Dataset/`):

```bash
python scripts/run_audit_stage0_to_2.py
python scripts/audit_stage6_1_integrity.py
```
