# Laporan Evaluasi Resmi Model AI (Stage 9) — DaunKu AI

> **Tanggal Evaluasi:** 30 November 2026  
> **Lingkungan Eksekusi:** Google Colab GPU — `Tesla T4` (14,56 GB VRAM), Python `3.13.16`, PyTorch `2.14.1+cu130`, Ultralytics `8.4.221`  
> **Protokol:** Evaluasi resmi **satu kali (*single-pass*)** pada **Locked Test Set** (`artifacts/splits/test_manifest.csv`) dan **Natural-Background Holdout** (`artifacts/splits/natural_background_holdout.csv`) menggunakan bobot model, parameter *Temperature Scaling*, dan *decision threshold* yang **dibekukan (frozen)** dari Stage 8. Tidak ada training ulang, tuning hyperparameter, maupun model selection pada Stage 9.  
> **Artefak Acuan Terverifikasi:**
> - `reports/stage9_evaluation/stage9_official_test_summary.json`
> - `reports/stage9_evaluation/stage9_task1_test_per_class.csv`, `stage9_task1_top_confused_pairs.csv`, `stage9_task1_error_examples.csv`
> - `reports/stage9_evaluation/stage9_task2_test_subgroup_species.csv`, `stage9_task2_error_examples.csv`
> - `reports/stage9_evaluation/stage9_task3_test_per_class.csv`, `stage9_task3_top_confused_pairs.csv`, `stage9_task3_error_examples.csv`
> - `reports/stage9_evaluation/stage9_task4a_test_per_class.csv`
> - `notebooks/stage9_official_test_evaluation.ipynb`

---

## 1. Ringkasan Eksekutif Evaluasi Locked Test Set

Keempat model baseline DaunKu AI menunjukkan **generalisasi yang sangat konsisten** dari Stage 6 Validation (`val_thresh` / `stage6_val`) ke **Locked Test Set** yang sepenuhnya belum pernah dilihat saat training maupun tuning:

| Task AI | Arsitektur Baseline | Jumlah Gambar Test | Parameter Frozen (Stage 8) | Metrik Utama (Val → **Locked Test**) | Metrik Pendukung & Kalibrasi (**Locked Test**) |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Task 1: Species ID** *(68 single-species)* | `EfficientNet-B0` | 6.047 | `T = 0.60495` | Macro F1: `0.9683` → **`0.9650`** | Top-1 **`97,60%`**, Top-3 **`99,29%`**, Weighted F1 **`0.9760`**, ECE **`0.1601 → 0.0084`** |
| **Task 2: Condition** *(Healthy vs Unhealthy)* | `MobileNetV3-Small` | 2.841 | `T = 1.85590`, `thr = 0.77` | Bal. Acc: `0.9736` → **`0.9693`** *(thr `0.77`)* / **`0.9733`** *(thr `0.50`)* | **ROC-AUC `0.9953`**, PR-AUC Unhealthy **`0.9989`** / Healthy **`0.9801`**, ECE **`0.0219 → 0.0112`** |
| **Task 3: Disease/Symptom** *(50 kelas terwakili)* | `EfficientNet-B0` | 2.854 | `T = 0.71888` | Macro F1: `0.8745` → **`0.8514`** | Top-1 **`92,19%`**, Top-3 **`99,09%`**, Weighted F1 **`0.9195`**, ECE **`0.0592 → 0.0091`** |
| **Task 4A: Object/Leaf Detection** *(70 kelas atomik)* | `YOLOv8n` | 3.933 *(7.332 box)* | `imgsz = 640`, `best.pt` | `mAP@0.50:0.95`: `0.5062` → **`0.4932`** | **`mAP@0.50 = 0.6465`**, Precision **`0.6956`**, Recall **`0.6133`** |

**Temuan Kunci Lintas-Model:**
1. **Selisih Val vs Test minimal:** Penurunan performa di Locked Test berada di kisaran `0,003–0,023` pada seluruh task, menandakan pemisahan *group-aware* (`meta_component_id`) dan strategi *early stopping* pada `inner_val` berhasil mencegah *data leakage* dan *overfitting*.
2. **Kalibrasi probabilitas berhasil pada seluruh classifier:** *Temperature Scaling* yang di-fit pada `val_cal` (Stage 8) secara konsisten menurunkan *Expected Calibration Error (ECE)* pada Locked Test hingga **`≤ 0.0112`** (~1,1%): Task 1 (`0.1601 → 0.0084`), Task 2 (`0.0219 → 0.0112`), dan Task 3 (`0.0592 → 0.0091`).

---

## 2. Analisis Detail per Task pada Locked Test Set

### A. Task 1 — Plant Species Identification (`EfficientNet-B0`, 68 Single-Species)
- **Sampel Test:** `6.047` gambar (seluruh 68 kelas hadir), waktu inferensi `236,0` detik (~39 ms/gambar pada batch 128 di T4).
- **Performa Global:** Top-1 Accuracy **`97,60%`** (`5.902` benar, `145` salah), Top-3 Accuracy **`99,29%`**, Macro F1 **`0.9650`**, Weighted F1 **`0.9760`**.
- **Distribusi Per-Kelas:** **63 dari 68 kelas** mencapai `F1 ≥ 0.900`, dengan **F1 minimum = `0.8197`** (0 kelas kolaps). Strategi *smoothed inverse-sqrt class weights* yang diterapkan pasca-pilot Stage 8.1 terbukti bertahan di Locked Test: kelas terkecil `Dracaena angolensis` (`support = 4`) mencapai **F1 = `0.8571`** (`precision = 1.000`, `recall = 0.750`).
- **5 Kelas dengan F1 Terendah (Locked Test):**
  1. `Pelargonium xdomesticum` (`F1 = 0.8197`, P=`0.926`, R=`0.735`, support=`34`)
  2. `Inch Plant (Tradescantia zebrina)` (`F1 = 0.8293`, P=`0.708`, R=`1.000`, support=`17`)
  3. `Dracaena angolensis` (`F1 = 0.8571`, P=`1.000`, R=`0.750`, support=`4`)
  4. `CrassulaPortulaca` (`F1 = 0.8679`, P=`0.793`, R=`0.958`, support=`48`)
  5. `Pedilanthus` (`F1 = 0.8913`, P=`0.953`, R=`0.837`, support=`49`)
- **Pasangan Tertukar Teratas (*Top Confused Pairs*):**
  1. `Tradescantia (Tradescantia fluminensis)` → `Inch Plant (Tradescantia zebrina)` (**7×** — satu genus *Tradescantia*)
  2. `Kalanchoesect Bryophyllum` → `Aloe Vera (Aloe barbadensis)` (**5×** — sama-sama sukulen)
  3. `Pedilanthus` → `Aglaonema (Aglaonema commutatum)` (**4×**)

---

### B. Task 2 — Plant Condition Classification (`MobileNetV3-Small`, Healthy vs Unhealthy)
- **Sampel Test:** `2.841` gambar (`528` Healthy, `2.313` Unhealthy, 20 kategori spesies), waktu inferensi `167,9` detik.
- **Performa Diskriminatif (Threshold-Independent):** **ROC-AUC = `0.9953`**, **PR-AUC (`Unhealthy`) = `0.9989`**, **PR-AUC (`Healthy`) = `0.9801`**.
- **Perbandingan Threshold Frozen (`0.77`) vs Default (`0.50`):**

| Threshold | Accuracy | Balanced Acc | Macro F1 | Sensitivity (`Unhealthy`) | Specificity (`Healthy`) | Confusion Matrix (TN / FP / FN / TP) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.77` (Frozen Stage 8)** | `95,95%` | `96,93%` | `0.9375` | `95,37%` | **`98,48%`** | `520 / 8 / 107 / 2.206` |
| **`0.50` (Default)** | **`97,08%`** | **`97,33%`** | **`0.9537`** | **`96,93%`** | `97,73%` | `516 / 12 / 71 / 2.242` |

- **Analisis Trade-off:** Pada Locked Test in-distribution, threshold `0.77` meminimalkan *false positive* (`FP = 8`, *specificity* `98,48%`) namun menaikkan *false negative* (`FN = 107`), sementara threshold `0.50` lebih seimbang (`FN = 71`, `Bal. Acc = 97,33%`). Namun, pada pengujian *zero-shot* **Natural-Background Holdout** (Bagian 3), threshold `0.77` justru mengungguli `0.50` (`Bal. Acc 92,04%` vs `89,94%`).
- **Analisis Subgroup per Spesies (20 Spesies di Locked Test, threshold `0.77`):**
  - **14 dari 20 spesies** mencapai akurasi **`100%`** (termasuk `Rubber Tree` 261 gambar, `Bitter Gourd` 47 gambar, `Eggplant` 41 gambar, serta `Tomato` `99,76%` dari 413 gambar dan `Arabian Jasmine` `98,73%` dari 866 gambar).
  - **3 spesies paling menantang (konsisten dengan Stage 6 Validation):**
    - `Potato (Solanum tuberosum)` (`support = 459`: 28 Healthy, 431 Unhealthy): `Acc = 93,25%`, `Bal. Acc = 84,72%`, `Spec = 75,00%` (latar tanah/cahaya liar *uncontrolled environment*).
    - `Rose (Rosa)` (`support = 397`: 155 Healthy, 242 Unhealthy): `Acc = 83,63%`, `Bal. Acc = 86,57%`, `Spec = 100,0%`, **`Sens = 73,14%`** (gejala bercak daun mawar tahap awal banyak lolos sebagai *Healthy*).
    - `Hibiscus (Hibiscus rosa-sinensis)` (`support = 83`: 52 Healthy, 31 Unhealthy): `Acc = 92,77%`, `Bal. Acc = 90,32%`, `Spec = 100,0%`, `Sens = 80,65%`.

---

### C. Task 3 — Disease / Symptom Diagnosis (`EfficientNet-B0`, 50 Kelas Terwakili)
- **Sampel Test:** `2.854` gambar (seluruh 50 kelas terwakili hadir), waktu inferensi `160,1` detik.
- **Performa Global:** Top-1 Accuracy **`92,19%`** (`2.631` benar, `223` salah), Top-3 Accuracy **`99,09%`**, Weighted F1 **`0.9195`**, Macro F1 **`0.8514`**, ECE pasca-kalibrasi **`0.0091`**.
- **Distribusi Per-Kelas:** **24 dari 50 kelas** mencapai **`F1 = 1.000`** dan **34 dari 50 kelas** mencapai **`F1 ≥ 0.900`**.
- **Kelas dengan Performa Rendah & Akar Masalah (Error Analysis):**
  - **3 kelas `F1 = 0.000` (seluruhnya dari subset `v3i` houseplants bervolume sangat kecil / multi-gejala / sinonim):**
    1. `Dehydration / Under-watering + Over-watering / Root Rot Indication` (`support = 3`; hanya 1 gambar di Train).
    2. `Dehydration / Under-watering + Sunburn (Solar Scorching)` (`support = 7`; sering diprediksi sebagai komponen tunggalnya `Dehydration / Under-watering`, 6×).
    3. `Mineral Deficiency (Chlorosis)` (`support = 9`; terpecah dengan label sinonimnya `Nutrient Deficiency (Chlorosis)` dan `Chlorosis (Nutrient / Abiotic)` — mengonfirmasi risiko `UD-03`).
  - **Gejala abiotik & mawar dengan F1 menengah (`0.40–0.65`):** `Dehydration / Under-watering` (`0.400`), `Sunburn` (`0.456`), `Over-watering` (`0.500`), `Fungal Leaf Spot (Rose)` (`0.615`), dan `Nutrient Deficiency` (`0.653`).
- **Pasangan Tertukar Teratas (*Top Confused Pairs*):**
  1. `Fungal Leaf Spot (Diplocarpon rosae / Cercospora)` → `None (Healthy)` (**25×** — sejalan dengan *false negative* mawar pada Task 2)
  2. `Sunburn (Solar Scorching)` → `Dehydration / Under-watering` (**11×** — gejala nekrosis tepi daun yang mirip)
  3. `Fungal Leaf Spot (Diplocarpon rosae / Cercospora)` → `Nutrient Deficiency (Chlorosis)` (**10×**)

---

### D. Task 4A — Object / Leaf Detection (`YOLOv8n`, 70 Kelas Atomik Terverifikasi, Non-Yellow)
- **Sampel Test:** `3.933` gambar (`7.332` ground-truth bounding boxes, 70 kelas), waktu evaluasi `73,7` detik.
- **Performa Global (IoU standar COCO):**
  - **Precision (mean):** **`0.6956`** | **Recall (mean):** **`0.6133`**
  - **`mAP@0.50` (IoU ≥ 0,50):** **`0.6465`** *(Stage 6 Val: `0.6716`)*
  - **`mAP@0.50:0.95`:** **`0.4932`** *(Stage 6 Val: `0.5062`)*
- **Breakdown per Kategori Semantik (Locked Test):**

| Kategori Semantik | Jumlah Kelas | Mean `AP@0.50` (Locked Test) | Mean `AP@0.50:0.95` (Locked Test) | Evaluasi |
| :--- | :---: | :---: | :---: | :--- |
| **Coffee — Leaf Localization (`leaf`)** | 1 | **`0.9059`** | **`0.8244`** | Sangat presisi untuk lokalisasi daun |
| **goletplant — Whole-Plant Species** | 52 | **`0.7487`** | **`0.5794`** | Kuat untuk detektor ringan `YOLOv8n` |
| **v3i — Plant Object** | 10 | `0.3628` | `0.2399` | Tumpang tindih nama spesies dengan `goletplant` |
| **v3i — Houseplants Symptom (`Unhealthy-*`)** | 7 | `0.2558` | `0.1670` | Gejala mikro/difus tidak cocok sebagai bbox tunggal |

---

## 3. Evaluasi Ketahanan (*Robustness*): Natural-Background Holdout (`689` Foto Unik Marigold)

Pengujian dilakukan pada **689 foto unik `Marigold (Tagetes erecta)`** berlatar belakang alami (`273` Healthy, `416` Unhealthy) yang sepenuhnya diisolasi dari Train/Val/Test (`natural_background_holdout.csv`, dideduplikasi dari 3 salinan sumber).

### A. Zero-Shot Cross-Species Robustness pada Task 2 (`MobileNetV3-Small`)
Meskipun spesies *Marigold* **tidak pernah dilatih pada Task 2**, model mampu menggeneralisasi deteksi kondisi sehat vs sakit pada latar belakang alami dengan sangat baik:
- **ROC-AUC:** **`0.9770`** | **PR-AUC (`Unhealthy`):** **`0.9837`** | **PR-AUC (`Healthy`):** **`0.9699`**
- **Di Frozen Threshold `0.77`:** Accuracy **`92,74%`**, Balanced Accuracy **`92,04%`**, Macro F1 **`0.9236`**, Sensitivity **`95,43%`**, Specificity **`88,65%`** (`TN=242, FP=31, FN=19, TP=397`).
- **Di Default Threshold `0.50`:** Accuracy `91,58%`, Balanced Accuracy `89,94%`, Macro F1 `0.9094`, Sensitivity `97,84%`, Specificity `82,05%` (`TN=224, FP=49, FN=9, TP=407`).
- **Makna:** *Threshold optimization* di Stage 8 (`0.77`) terbukti **menaikkan *Balanced Accuracy* sebesar +2,10 poin dan *Specificity* sebesar +6,60 poin** pada domain spesies baru berlatar alami.

### B. Diagnostik Out-of-Distribution (OOD) pada Task 1 (`EfficientNet-B0`)
Karena *Marigold* tidak termasuk 68 spesies training Task 1, pengujian ini mengukur perilaku *closed-set softmax* saat menerima spesies asing:
- **Mean Calibrated Confidence:** **`0.8631`** | **Median Confidence:** **`0.9633`**
- **Persentase foto OOD dengan confidence ≥ 0,80:** **`73,73%`**
- **Top Prediksi Salah:** `Hibiscus (Hibiscus rosa-sinensis)` (**421/689 = 61,1%**), `Rose (Rosa)` (**204/689 = 29,6%**), `Pedilanthus` (`56`).
- **Interpretasi Ilmiah (Temuan Kritis):** Sebanyak **90,7%** foto *Marigold* diprediksi sebagai `Hibiscus` atau `Rose` karena ketiganya berasal dari dataset lapangan yang sama (*background & pencahayaan serupa*). Ini merupakan bukti empiris nyata atas **risiko *background confounding* dan *closed-set OOD overconfidence*** yang sebelumnya dihipotesiskan pada Stage 7.

---

## 4. Keterbatasan Jujur & Rekomendasi Sebelum Deployment Produksi

1. **Tambahkan Mekanisme *OOD / Unknown Species Rejection* untuk Task 1:**  
   Soft-probability standar (meski sudah dikalibrasi *Temperature Scaling*) tidak cukup menolak spesies di luar 68 kelas ketika *background* mirip. Untuk aplikasi DaunKu produksi, tambahkan *OOD detector* berbasis *Energy Score* / *feature-space distance (Mahalanobis)* atau kelas eksplisit `Other / Unknown Plant`.
2. **Konsolidasi Label Sinonim & Multi-Label untuk Task 3 (`UD-01` & `UD-03`):**  
   Penyatuan label sinonim (misal `Mineral Deficiency (Chlorosis)` + `Nutrient Deficiency (Chlorosis)` + `Chlorosis`; `Healty leaf` + `None (Healthy)`) serta pendekatan *multi-label* (`BCEWithLogitsLoss`) untuk gejala majemuk `v3i` akan langsung mengangkat Macro F1 Task 3.
3. **Pemisahan Peran Task 4A dalam Pipeline Aplikasi:**  
   Gunakan `YOLOv8n` terutama untuk **lokalisasi daun/tanaman (`leaf` AP@0.50 `0.906` & 52 *whole-plant* `0.749`)**, bukan untuk diagnosis gejala `v3i` (`0.256`). Diagnosis penyakit tetap ditangani oleh **Task 3 (Classifier)** yang mencapai Top-3 `99,09%`.
4. **Pengayaan Data Gejala Dini Mawar & Kentang Alami:**  
   Penambahan sampel foto lapangan beresolusi tinggi untuk gejala bercak awal `Rose` dan daun `Potato` sehat akan langsung memperbaiki titik lemah utama pada Task 2 dan Task 3.
5. **Integrasi & Ekspor Produksi (Tahap Berikutnya):**  
   Keempat model baseline (`EfficientNet-B0`, `MobileNetV3-Small`, `YOLOv8n`) berukuran ringan dan sangat siap diekspor ke **ONNX / TorchScript / TFLite** bersama parameter kalibrasi frozen (`T1 = 0.60495`, `T2 = 1.85590` + `thr = 0.77`, `T3 = 0.71888`) untuk integrasi backend/mobile DaunKu.
