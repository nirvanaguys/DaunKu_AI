# Model Card — DaunKu AI (`v0.1.0`)

> **Tanggal Serah Terima:** 3 Desember 2026  
> **Versi Model & Pipeline:** `0.1.0`  
> **Versi Dataset Kanonis:** Stage 5–6 (`85.022` gambar mentah teraudit dari 14 koleksi; `SPLIT_SEED = 42`, *group-aware* `meta_component_id`)  
> **Dokumen Acuan Terkait:** `reports/stage9_official_evaluation_report.md`, `reports/care_knowledge_sources.md`, `reports/api_documentation.md`, `reports/flutter_integration_contract.md`

---

## 1. Tujuan & Ruang Lingkup Penggunaan

**DaunKu AI (`v0.1.0`)** adalah sistem AI modular multi-task untuk aplikasi mobile **DaunKu** yang membantu pengguna melakukan:
1. **Identifikasi jenis tanaman** dari foto daun/tanaman (*Task 1*).
2. **Deteksi indikasi kondisi kesehatan umum** (`Healthy` vs `Unhealthy`) (*Task 2*).
3. **Indikasi penyakit atau gejala visual daun** untuk tanaman dalam cakupan data patologi (*Task 3*).
4. **Lokalisasi objek/daun opsional** sebagai metadata visual (*Task 4A*).
5. **Pemberian panduan perawatan kultural aman** melalui basis pengetahuan terpisah (`configs/care_knowledge_base.yaml`) yang dilengkapi *abstention* ketika keyakinan rendah atau di luar cakupan.

**Bukan Tujuan Penggunaan (*Out-of-Scope*):**
- Bukan alat diagnosis laboratorium fitopatologi pasti.
- Tidak memberikan resep dosis pestisida/fungisida kimia sintetis.
- Tidak mendukung spesies di luar 68 kelas terlatih (dan tidak mendukung diagnosis penyakit untuk 48 spesies non-patologi).

---

## 2. Ringkasan 4 Model Terlatih & Parameter Frozen (`v0.1.0`)

| Komponen | Arsitektur | Input | Cakupan Kelas | Checkpoint (`models/`) | Parameter Kalibrasi / Threshold Frozen |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Task 1 — Species ID** | `EfficientNet-B0` (ImageNet-1K) | `224 × 224` | **68** single-species (`20` in-scope patologi, `48` non-patologi) | `stage8_task1_full_efficientnet_b0_best.pt` (16,7 MB) | `T = 0.60495` |
| **Task 2 — Condition** | `MobileNetV3-Small` (ImageNet-1K) | `224 × 224` | **2** (`Healthy=0`, `Unhealthy=1`) | `stage8_task2_condition_mobilenetv3_small_best.pt` (6,2 MB) | `T = 1.85590`, `thr_unhealthy = 0.77` |
| **Task 3 — Disease/Symptom** | `EfficientNet-B0` (ImageNet-1K) | `224 × 224` | **50** kelas gejala/penyakit terwakili (95 pasangan spesies–penyakit) | `stage8_task3_disease_efficientnet_b0_best.pt` (16,6 MB) | `T = 0.71888` |
| **Task 4A — Detection (Opsional)** | `YOLOv8n` (COCO, anchor-free) | `640 × 640` | **70** kelas atomik terverifikasi (Non-Yellow) | `best.pt` (6,5 MB) | `min_det_conf = 0.35`, `iou_nms = 0.45` |

---

## 3. Data Pelatihan, Pembagian, & Kebijakan Anti-Leakage

- **Sumber Data:** 14 folder koleksi publik lokal (`Dataset/`, read-only, `85.022` gambar valid, 0 file rusak). Duplikat persis (SHA-256) dan near-duplicate (dHash + validasi visual) dikelompokkan dalam `meta_component_id`.
- **Anti-Leakage Intra-Task:** Terverifikasi secara terprogram **0 overlap `meta_component_id`** pada ke-6 pasangan `(inner_train, inner_val, stage6_val, locked_test)` di seluruh 4 task.
- **Isolasi Evaluasi:**
  - `inner_val` (~15% dari Train Stage 6): *early stopping* dan *model selection*.
  - `stage6_val`: dibagi 2 fold group-aware (`val_cal` untuk *Temperature Scaling*, `val_thresh` untuk *threshold* & evaluasi validation).
  - `test_manifest.csv` (**Locked Test Set**): dikunci total selama Stage 8 dan hanya dievaluasi **satu kali** pada Stage 9.
  - `natural_background_holdout.csv` (**689 foto unik Marigold alami**): hanya dipakai untuk evaluasi ketahanan (*robustness*) pasca-pembekuan.

---

## 4. Metrik Evaluasi Resmi (Stage 9 — Locked Test Set & Holdout)

| Task AI | Locked Test | Metrik Utama | Metrik Pendukung & Kalibrasi |
| :--- | :---: | :--- | :--- |
| **Task 1 — Species ID** | `6.047` | **Macro F1 `0.9650`** | Top-1 **`97,60%`**, Top-3 **`99,29%`**, ECE **`0.1601 → 0.0084`**, 63/68 kelas F1≥0,90 (`Min F1 = 0.8197`) |
| **Task 2 — Condition** | `2.841` | **Bal. Acc `96,93%`** *(thr `0.77`)* / **`97,33%`** *(thr `0.50`)* | **ROC-AUC `0.9953`**, PR-AUC `0.9989` / `0.9801`, ECE **`0.0219 → 0.0112`** |
| **Task 3 — Disease** | `2.854` | **Macro F1 `0.8514`** | Top-1 **`92,19%`**, Top-3 **`99,09%`**, Weighted F1 **`0.9195`**, ECE **`0.0592 → 0.0091`** |
| **Task 4A — Detection** | `3.933` *(7.332 box)* | **`mAP@0.50:0.95 = 0.4932`** | **`mAP@0.50 = 0.6465`** (`Coffee Leaf` **`0.9059`**, `goletplant 52 cls` **`0.7487`**, `v3i` `0.26–0.36`) |
| **Holdout Marigold (689 unik)** | `689` | Task 2 *Zero-Shot* **ROC-AUC `0.9770`** | Thr `0.77`: Acc **`92,74%`**, Bal. Acc **`92,04%`**, Macro F1 **`0.9236`** |

---

## 5. Keterbatasan, Risiko, & Mitigasi pada Pipeline (`v0.1.0`)

1. ***Closed-Set OOD Overconfidence* pada Task 1:**  
   Pada 689 foto Marigold (spesies asing di luar 68 kelas), `73,73%` foto tetap mendapat confidence ≥ 0,80 karena kemiripan *background* dengan `Hibiscus`/`Rose`.  
   **Mitigasi:** Pipeline menerapkan evaluasi 3 sinyal *uncertainty* (`min_confidence`, `max_normalized_entropy`, `min_top1_top2_margin`) dan mencantumkan disclaimer eksplisit bahwa hasil adalah estimasi visual.
2. **48 Spesies Tanpa Data Penyakit (`OUT_OF_PATHOLOGY_SCOPE`):**  
   Hanya 20 spesies tunggal (+ `Houseplants Multi-Species`) yang memiliki label penyakit di Task 3.  
   **Mitigasi:** Pipeline otomatis mengembalikan `result_state = OUT_OF_PATHOLOGY_SCOPE` beserta panduan perawatan preventif umum kelompok tanaman.
3. **3 Kelas Reliabilitas Rendah di Task 3 (`F1 = 0.000` di Locked Test):**  
   `Mineral Deficiency (Chlorosis)` dan 2 kombinasi multi-gejala `v3i` (`Dehydration + Over-watering`, `Dehydration + Sunburn`) ditandai `low_abstain_recommended` di `care_knowledge_base.yaml` sehingga pipeline otomatis menahannya ke `UNCERTAIN_DISEASE`.
4. **Gejala Dini Mawar & Kentang Latar Alami:**  
   Subgroup tersulit Task 2/3 adalah `Rose` (*sensitivity* `73,1%` pada bercak awal) dan `Potato` (*specificity* `75,0%` pada foto kebun *uncontrolled*).
5. **Privasi Data Pengguna:**  
   Layanan FastAPI (`src/daunku_ai/api/app.py`) memproses gambar unggahan **hanya di memori** dan tidak menyimpannya ke disk server AI.

---

## 6. Instruksi Reproduksi Eksperimen & Layanan

1. **Audit Data & Split (Lokal):**
   ```powershell
   python scripts/run_audit_stage0_to_2.py
   python scripts/audit_stage6_1_integrity.py
   ```
2. **Training & Evaluasi Resmi (Google Colab GPU T4):**
   Jalankan berurutan notebook di `notebooks/`: `stage8_task1_pilot.ipynb` → `stage8_task1_full.ipynb` → `stage8_task2_condition.ipynb` → `stage8_task3_disease.ipynb` → `stage8_task4_detection.ipynb` → `stage9_official_test_evaluation.ipynb`.
3. **Pengujian & Layanan API Lokal:**
   ```powershell
   .\.venv\Scripts\pytest.exe -v tests/
   $env:PYTHONPATH = "src"
   .\.venv\Scripts\uvicorn.exe daunku_ai.api.app:app --host 0.0.0.0 --port 8000
   ```
