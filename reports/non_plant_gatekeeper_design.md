# Analisis & Rancangan Non-Plant / Leaf Gatekeeper (`NOT_A_PLANT` Guard) — DaunKu AI

> **Tanggal:** 7 Desember 2026  
> **Status:** Dokumen Analisis & Rancangan — Menunggu Persetujuan Implementasi (**Belum ada perubahan kode pipeline maupun training baru**)  
> **Latar Belakang Masalah:** Pada pengujian nyata (*live testing*), ketika pengguna mengunggah foto objek selain daun/tanaman (misalnya manusia/wajah, benda ruangan, elektronik, dll.), pipeline inferensi saat ini masih dapat mengklasifikasikannya sebagai salah satu dari 68 spesies tanaman dengan skor >30% (bahkan >55%).  
> **Tujuan:** Merancang mekanisme penyaring (*Gatekeeper*) agar sistem **hanya memproses foto daun/tanaman** dan secara jujur menolak objek non-tanaman (`NOT_A_PLANT`) tanpa merusak akurasi 68 kelas tanaman yang sudah tervalidasi di Stage 9.

---

## 1. Analisis Akar Masalah (*Root Cause Analysis*)

Mengapa model saat ini masih memprediksi foto manusia atau benda asing sebagai tanaman?

1. **Sifat *Closed-Set Softmax* pada Task 1 (`EfficientNet-B0`, 68 kelas):**
   - Seluruh 68 kelas output Task 1 adalah spesies tanaman (tidak ada kelas `Non-Plant` / `Background`).
   - Fungsi `softmax` secara matematis memaksa total probabilitas $\sum_{i=1}^{68} p_i = 1.0$. Artinya, gambar apa pun—termasuk wajah manusia, tangan, meja, atau kertas—**pasti** diproyeksikan ke salah satu dari 68 kelas.
2. **Efek *Temperature Sharpening* (`T1 = 0.60495 < 1.0`):**
   - Di Stage 8.2, `EfficientNet-B0` dilatih dengan `label_smoothing = 0.1`, sehingga *Temperature Scaling* menghasilkan `T = 0.60495` untuk mempertajam probabilitas pada data in-distribution.
   - Efek sampingnya pada data *Out-of-Distribution (OOD)* (non-tanaman): logit mentah yang sebenarnya lemah ikut "dipertajam" oleh pembagian `logits / 0.60495`, sehingga confidence pasca-softmax tampak jauh lebih tinggi dari kenyataannya (konsisten dengan temuan *OOD overconfidence* pada Stage 9 Holdout).
3. **Belum Ada Gerbang Pra-Klasifikasi (*Non-Plant Gatekeeper*):**
   - Di `src/daunku_ai/inference/pipeline.py`, tahap validasi (`validator.py`) hanya mengecek **integritas file biner** (format JPEG/PNG, ukuran ≤10 MB, resolusi 64–8192 px), bukan **konten visual**.
   - Sementara `Task 4A (YOLOv8n)` dirancang sebagai *metadata opsional* (`DETECTION_NOT_AVAILABLE` tidak menghentikan Task 1–3).
4. **Mengapa `Task 4A (YOLOv8n)` Tidak Bisa Langsung Dijadikan *Hard Gate* Tunggal?**
   - `Task 4A` hanya dilatih pada 3 sub-dataset ber-bounding-box (`goletplant`, `Kopi`, `v3i`).
   - **6 komoditas penting tidak ada di data training deteksi Task 4A:** `Tomato`, `Potato`, `Rose`, `Arabian Jasmine`, `Rubber Tree`, dan `Hibiscus`. Jika `Task 4A` dijadikan syarat wajib lolos (*hard gate*), foto daun Tomat/Kentang/Mawar asli berisiko ikut ditolak (*False Rejection*).

---

## 2. Analisis Perbandingan 4 Opsi Solusi

| Opsi | Mekanisme | Kelebihan | Kelemahan / Risiko | Kebutuhan Training |
| :--- | :--- | :--- | :--- | :---: |
| **Opsi A — Pretrained COCO Non-Plant Veto (`yolov8n.pt` COCO)** | Menjalankan detektor COCO standar (80 kelas umum: `person`, `chair`, `laptop`, `cell phone`, `dog`, `cat`, `car`, `bottle`, dll., kecuali `potted plant`) untuk menolak gambar yang didominasi objek non-tanaman. | **Sangat ampuh menangkis skenario uji manusia/benda sehari-hari**, 0 training ulang, bobot sangat kecil (~6 MB), tidak menurunkan recall daun asli. | Tidak mencakup tekstur non-COCO (mis. tembok polos, kertas teks, screenshot, batu, tanah kosong). *(Catatan: tangan yang memegang daun tidak boleh memicu false reject jika daun dominan).* | **Tidak perlu** |
| **Opsi B — *Feature-Space OOD Guard* pada Backbone Task 1** | Mengekstrak **Max-Logit / Energy Score** mentah (sebelum `T = 0.605`) + **Cosine Similarity / Jarak Mahalanobis** dari *embedding* 1280-dim Task 1 ke 68 *class centroids* Train Stage 6. | Menangkap gambar non-tanaman di luar kelas COCO (tembok, screenshot, teks, abstrak), overhead sangat kecil (<5 ms karena fitur sudah dihitung Task 1), ambang dikalibrasi objektif pada Stage 6 Validation. | Sensitif terhadap foto daun dengan kualitas/pencahayaan sangat ekstrem jika ambang terlalu ketat; tetap kurang eksplisit dibanding classifier biner terlatih. | **Tidak perlu** *(cukup 1× hitung 68 centroid dari Train Stage 6)* |
| **Opsi C — Classifier Biner Khusus `Task 0: Plant/Leaf vs Non-Plant` (`MobileNetV3-Small`)** | Melatih classifier biner ringan `MobileNetV3-Small` (~6 MB): Kelas `1 = Plant/Leaf` (dari Train Stage 6 seluruh 10 sub-dataset DaunKu) vs Kelas `0 = Non-Plant` (sampel negatif publik COCO/ImageNet non-tanaman: manusia, ruangan, benda, dokumen, hewan). | **Paling akurat & paling kuat secara akademis/sidang** (bisa diukur formal: AUROC, Recall Tanaman ≥98%, FPR Non-Plant ≤2%, serta Confusion Matrix). Menangkap manusia, benda, maupun tekstur abstrak dalam 1 model (~15 ms CPU). | Membutuhkan 1 sesi training singkat di Google Colab (~10–15 menit) dan penyiapan folder sampel negatif (COCO val/train non-plant). | **Perlu (cepat, ~10–15 menit di Colab)** |
| **Opsi D — Heuristik Warna Hijau (HSV) *(Tidak Direkomendasikan)*** | Memeriksa persentase piksel hijau pada foto. | Sangat sederhana. | **Gagal total secara ilmiah:** daun sakit/kering/klorosis/berwarna merah-ungu (*Poinsettia*, *BegoniaRex*, *Croton*, *Tradescantia*, *Late Blight*) tidak dominan hijau, sementara baju/tembok hijau justru lolos! | Tidak perlu |

---

## 3. Rancangan Arsitektur Rekomendasi (Gatekeeper Berlapis, Tanpa Memperlebar Scope)

Agar aman saat presentasi/sidang dosen **sekaligus** kuat secara metodologi AI, dirancang **Gatekeeper Tahap 0.5 (`Leaf / Plant Gatekeeper`)** yang dipasang tepat **setelah validasi file (`validator.py`) dan sebelum Task 1–3**:

```mermaid
flowchart TD
    IN["Input Foto Pengguna (POST /predict)"] --> V["1. Input Validation (Format, Ukuran, Resolusi, Integritas)"]
    V -- "Gagal" --> S_INV["TERMINAL: INVALID_INPUT (HTTP 413/415/422)"]
    V -- "Lolos" --> G["2. NEW — Plant / Leaf Gatekeeper (Stage 0.5)"]

    G --> G_CHK{"Apakah foto berisi Daun / Tanaman?"}
    G_CHK -- "Tidak (Manusia / Benda / Non-Tanaman)" --> S_NAP["TERMINAL BARU: NOT_A_PLANT (STOP — Tidak ke Task 1–3)"]
    G_CHK -- "Ya (Terverifikasi Daun / Tanaman)" --> PIPE["3. Pipeline Existing (Single-Pass Task 1–3 + Optional Task 4A + Care KB)"]
    PIPE --> OUT["Hasil Diagnosis (HEALTHY / DISEASE_INDICATION / UNCERTAIN / OUT_OF_SCOPE)"]
```

### Pilihan Implementasi yang Direkomendasikan (Tersedia 2 Jalur)

#### Jalur 1 — **Paling Direkomendasikan (Akurat & Kuat untuk Sidang): `Task 0` Binary Gatekeeper (`MobileNetV3-Small`) + Optional Human Veto**
1. **Model `Task 0` (`stage8_task0_plant_gate_mobilenetv3_small_best.pt`, ~6 MB):**
   - **Data Positif (`Plant/Leaf = 1`):** ~10.000 sampel berimbang diambil **hanya dari `Train Stage 6`** (mencakup seluruh 68 spesies + daun sakit parah/cokelat/kuning + latar alami Kentang/Mawar/Melati agar daun tidak sehat tetap lolos!).
   - **Data Negatif (`Non-Plant = 0`):** ~10.000 gambar dari dataset publik non-tanaman (misal **COCO `val2017` + subset `train2017`** yang **mengecualikan** kategori `potted plant` & `broccoli` — berisi manusia/wajah, ruangan, gadget, kendaraan, hewan, makanan, kertas, dll. — dapat diunduh langsung di Colab tanpa menambah folder `Dataset/`).
   - **Validasi & Locked Test Anti-Leakage:**
     - Positif validasi/test diambil dari `validation_manifest.csv` dan `test_manifest.csv` Stage 6 (tidak pernah dilihat saat training `Task 0`).
     - Negatif validasi/test di-split terpisah (0 overlap) dari negatif training.
   - **Kalibrasi & Threshold:** Fit *Temperature Scaling* (`T0`) dan pilih `tau_plant` pada Validation dengan target **Recall Tanaman ≥ 98,5%** (nyaris tidak pernah menolak daun asli) sambil menekan **False Acceptance Non-Plant ≤ 2%**.
2. **Keuntungan Besar saat Sidang Dosen:**
   - Ada **metrik evaluasi formal** (AUROC, FPR@98%TPR, Confusion Matrix Plant vs Non-Plant) yang dapat dibuktikan di laporan & presentasi.
   - Foto manusia, tangan kosong, kursi, botol, wajah, tembok, teks, layar HP, hewan, dll. **ditolak bersih dengan `NOT_A_PLANT`**.
   - Ukuran total model hanya bertambah ~6 MB (46 MB → ~52 MB) dan tambahan latensi CPU hanya ~15–20 ms/gambar.

#### Jalur 2 — **Opsi Cepat Tanpa Training Ulang (Jika Butuh Solusi Instan Hari Ini): COCO Veto + Feature-Space OOD Guard**
1. **Lapisan 1 — COCO Non-Plant Veto (`yolov8n.pt` pretrained COCO):**
   - Jika mendeteksi `person` (atau kelas non-tanaman COCO dominan seperti `laptop`, `cell phone`, `chair`, `bottle`, `car`, `dog`, `cat`) dengan `conf >= 0.45` dan rasio area bbox ≥ 30% gambar, **sementara** tidak terdeteksi `potted plant` (COCO) maupun objek tanaman Task 4A (`conf >= 0.40`), langsung tolak sebagai `NOT_A_PLANT`.
   - **Catatan khusus kasus "tangan memegang daun":** Bbox `person` yang hanya muncul di pinggir (<25% area) atau disertai deteksi daun/tanaman tidak memicu penolakan.
2. **Lapisan 2 — Feature-Space OOD Guard (Centroid Cosine + Raw Energy Score pada Task 1):**
   - Menghitung 68 *class centroids* 1280-dim dari `inner_train` Task 1 (1× eksekusi skrip, disimpan ke `artifacts/task1_ood_centroids.npz`, ~350 KB).
   - Mengkalibrasi ambang `min_max_cosine_sim` dan `max_energy_score` pada **Stage 6 Validation (`val_thresh`)** untuk mempertahankan Recall Tanaman ≥ 97% sambil menolak gambar non-COCO (tembok, dokumen, screenshot, tekstur acak).

> **Rekomendasi Utama:** **Jalur 1 (`Task 0` Binary Gatekeeper `MobileNetV3-Small`)** jauh lebih bersih, lebih tahan terhadap kasus "tangan memegang daun", dan punya bukti statistik formal untuk dosen penguji. Waktu training di Colab T4 hanya **~10–15 menit**.

---

## 4. Rancangan Perubahan Kontrak API, Knowledge Base, & Flutter (Minimal & Backward-Compatible)

Jika rancangan ini disetujui, perubahan yang diperlukan sangat terfokus dan tidak merusak struktur yang ada:

1. **Status Terminal Baru (`schemas.py` & `care_knowledge_base.yaml`):**
   - Menambahkan terminal `result_state` ke-7: **`NOT_A_PLANT`**.
   - Payload respons (`HTTP 200 OK` — konsisten dengan status bisnis lainnya, `plant = null`, `condition = null`, `disease = null`, `confidence = null`):
     ```json
     {
       "status": "success",
       "model_version": "0.1.1",
       "result_state": "NOT_A_PLANT",
       "recommendation_status": "rejected_non_plant",
       "validation": { "is_valid": true, "width": 800, "height": 600, "format": "JPEG" },
       "plant": null,
       "condition": null,
       "disease": null,
       "detection": { "detection_state": "DETECTION_SKIPPED", "num_boxes": 0, "boxes": [] },
       "care_recommendation": {
         "title_id": "Objek Bukan Daun atau Tanaman",
         "message_id": "Foto yang diunggah tidak terdeteksi sebagai daun atau tanaman. Silakan unggah foto daun atau tanaman yang jelas agar DaunKu AI dapat melakukan analisis.",
         "care_actions": [
           "Arahkan kamera langsung ke helai daun atau tanaman yang ingin diperiksa.",
           "Pastikan daun memenuhi sebagian besar bingkai foto dengan pencahayaan cukup.",
           "Hindari memfoto wajah, benda ruangan, atau dokumen."
         ]
       },
       "disclaimer": "..."
     }
     ```
2. **Integrasi `daunku_app` (`diagnosis_service.dart`):**
   - Menambahkan penanganan eksplisit untuk `result_state == 'NOT_A_PLANT'` pada `DiagnosisService._callAiService(...)`: melempar `ValidationException(care['message_id'])` (atau menampilkan pesan penolakan bersih di halaman hasil tanpa confidence palsu).
   - **Bonus UX penting:** Memindahkan pemotongan kuota (`useQuota`) agar tidak mengurangi kuota pengguna bila gambar ditolak oleh `INVALID_INPUT` atau `NOT_A_PLANT` (opsional, sesuai persetujuan).
3. **Pengujian Wajib Sebelum Rilis (`v0.1.1`):**
   - Uji positif pada sampel **Stage 6 Validation & Locked Test** dari seluruh kelompok (termasuk daun sehat, daun sakit parah/kering, *Poinsettia* merah, *BegoniaRex*, Tomat, Kentang, Mawar, Kopi) → wajib lolos (`Recall Tanaman ≥ 98%`).
   - Uji negatif pada foto manusia/wajah, benda ruangan, teks/dokumen, tangan kosong, kendaraan, dan hewan → wajib ditolak sebagai `NOT_A_PLANT` (`False Acceptance ≤ 2%`).

---

## 5. Keputusan yang Diperlukan Sebelum Implementasi

Silakan pilih jalur mana yang ingin dieksekusi:
- **Opsi 1 (Rekomendasi Utama — Terbaik untuk Sidang):** Buat notebook Colab **Task 0 (`MobileNetV3-Small` Binary Plant/Leaf vs Non-Plant Gatekeeper)** → latih ~10–15 menit di Colab → integrasikan ke `src/daunku_ai/` & `daunku_app`.
- **Opsi 2 (Instan Tanpa Training Ulang):** Implementasikan langsung **COCO Non-Plant Veto (`yolov8n.pt`) + Task 1 Feature-Space OOD Guard** secara lokal sekarang.
- **Opsi 3 (Gabungan Maksimal):** Jalankan Opsi 2 dulu agar hari ini sudah aman dari foto manusia/benda, lalu upgrade ke Opsi 1 untuk bukti evaluasi formal di laporan/sidang.
