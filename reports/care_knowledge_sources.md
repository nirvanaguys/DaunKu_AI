# Sumber Referensi & Kebijakan Basis Pengetahuan Perawatan (Tahap 10) — DaunKu AI

> **Tanggal Penyusunan:** 1 Desember 2026  
> **Artefak Terkait:** `configs/care_knowledge_base.yaml`  
> **Cakupan:** 68 spesies tunggal Task 1 (8 kelompok profil perawatan preventif), 50 kelas penyakit/gejala Task 3 (termasuk 95 pasangan observasi spesies–penyakit), dan 6 status respons terminal (`result_state`).

---

## 1. Prinsip Penyusunan & Batasan Keselamatan

Sesuai pedoman pada `Rencana_Implementasi_AI_DaunKu.md` (Tahap 10, Bagian 6 & Bagian 7), basis pengetahuan `configs/care_knowledge_base.yaml` dirancang dengan empat aturan keselamatan utama:

1. **Pemisahan Prediksi Visual dari Panduan Perawatan:**  
   Model AI (Task 1–4A) hanya mengeluarkan prediksi visual dan skor probabilitas terkalibrasi. Seluruh narasi gejala, kemungkinan penyebab, langkah perawatan, serta peringatan diambil secara deterministik dari `configs/care_knowledge_base.yaml` (tidak dihasilkan bebas/halusinasi).
2. **Pembedaan Tegas Gejala, Kemungkinan Penyebab, dan Tindakan:**  
   Setiap entri di `condition_entries` memisahkan secara eksplisit `visual_symptoms`, `possible_causes`, `care_actions`, `similarity_warning`, dan `when_to_escalate`, serta menggunakan istilah **"Indikasi"** karena foto tunggal tidak menggantikan uji laboratorium fitopatologi.
3. **Kebijakan Tanpa Resep Dosis Pestisida Kimia Sintetis:**  
   Rekomendasi difokuskan pada praktik budidaya aman (*Pengendalian Hama Terpadu / IPM non-kimiawi*): sanitasi daun sakit, sterilisasi alat pangkas, pengaturan drainase & penyiraman pangkal akar, sirkulasi udara, aklimatisasi cahaya, pemasangan perangkap likat kuning, dan isolasi tanaman. Untuk serangan berat pada tanaman pangan/perkebunan, pengguna diarahkan berkonsultasi dengan penyuluh pertanian setempat.
4. **Kejujuran Ketidakpastian (*Abstention*):**  
   - Jika input tidak valid (`INVALID_INPUT`), proses berhenti sebelum Knowledge Base.
   - Jika keyakinan spesies rendah atau di luar 68 kelas (`SPECIES_UNCERTAIN`), sistem menolak memberikan saran spesifik dan hanya memberi panduan foto ulang.
   - Jika spesies termasuk **48 spesies tanpa dukungan data penyakit** (`OUT_OF_PATHOLOGY_SCOPE`), sistem hanya menampilkan perawatan preventif umum kelompok tanaman tersebut.
   - Jika kondisi daun tidak sehat namun keyakinan gejala rendah, terjadi konflik spesies–penyakit, atau jatuh pada **kelas dengan reliabilitas rendah (`locked_test_f1 < 0.40`, ditandai `low_abstain_recommended`)**, sistem menahan diagnosis spesifik (`UNCERTAIN_DISEASE`) dan memberikan panduan pemeriksaan dasar yang aman.

---

## 2. Daftar Kode Sumber Referensi Resmi (`source_refs`)

Setiap entri pada `care_group_profiles` dan `condition_entries` di `configs/care_knowledge_base.yaml` mencantumkan kode referensi berikut:

| Kode Referensi | Lembaga / Publikasi Acuan | Cakupan Penggunaan dalam Knowledge Base |
| :--- | :--- | :--- |
| **`FAO-IPM`** | **Food and Agriculture Organization of the United Nations (FAO)** — *Integrated Pest Management (IPM) Guidelines & Good Agricultural Practices (GAP)* | Prinsip pengendalian hama terpadu, sanitasi kebun, rotasi tanaman, pengelolaan vektor virus (kutu kebul/aphid), dan pencegahan penyebaran patogen tular-tanah/air. |
| **`CABI-CPC`** | **CABI Compendium — Crop Protection / PlantwisePlus Knowledge Bank** (https://www.cabidigitallibrary.org / https://plantwiseplusknowledgebank.org) | Lembar fakta gejala lapangan, kisaran inang, dan pengelolaan kultural patogen tropis seperti *Phytophthora infestans*, *Colletotrichum* spp., *Begomovirus* (*TYLCV*, *MYMV*, *YVMV*, *SYMV*), serta hama sayuran tropis. |
| **`APS-COMPENDIA`** | **American Phytopathological Society (APS)** — *Compendium of Tomato Diseases and Pests*, *Compendium of Potato Diseases*, *Compendium of Rose Diseases and Pests*, & *Compendium of Ornamental Foliage Plant Diseases* | Deskripsi diagnostik bercak daun jamur (*Alternaria*, *Cercospora*, *Passalora fulva*, *Diplocarpon rosae*), bercak bakteri (*Xanthomonas*, *Pseudomonas*), embun tepung (*Erysiphales*), embun bulu, dan karat (*Pucciniales*). |
| **`UC-IPM-VEG`** | **University of California Statewide Integrated Pest Management Program (UC IPM)** — *Pest Management Guidelines: Tomato, Potato, Eggplant, Cucurbits* (https://ipm.ucanr.edu) | Pengelolaan non-kimiawi *early/late blight*, bercak bakteri, pengorok daun (*Liriomyza*), dan tungau (*Tetranychidae*). |
| **`UC-IPM-ORNAMENTALS`** | **UC IPM** — *Floriculture and Ornamental Nurseries / Roses & Hibiscus Pest Notes* | Sanitasi pemangkasan, penyiraman pangkal akar, dan manajemen kelembapan tajuk pada mawar, kembang sepatu, dan tanaman hias berbunga. |
| **`UC-IPM-ABIOTIC`** | **UC IPM** — *Abiotic Disorders of Landscape & Indoor Plants (Sunburn, Water Deficit, Excess Water / Edema, & Mineral Deficiencies)* | Pembedaan gejala abiotik (*under-watering*, *over-watering / root rot*, *solar scorching / sunburn*, dan klorosis defisiensi hara) serta langkah koreksi media/lingkungan. |
| **`RHS-HOUSEPLANTS`** | **Royal Horticultural Society (RHS)** — *Houseplants, Succulents, Ferns, & Orchids Growing Guides* (https://www.rhs.org.uk/plants/types/houseplants) | Panduan perawatan preventif untuk tanaman daun tropis indoor (*Araceae*, *Ficus*, *Dracaena*, *Chlorophytum*), sukulen/kaktus (*soak-and-dry*), pakis, dan anggrek epifit. |
| **`RHS-DISEASES`** | **Royal Horticultural Society (RHS)** — *Plant Diseases & Disorders Advice (Rose Black Spot, Powdery Mildew, Rust)* | Praktik kebersihan serasah daun gugur dan pemangkasan ventilasi tajuk pada tanaman taman dan pot. |
| **`BALITSA-HORTI`** | **Kementerian Pertanian RI — Balai Penelitian Tanaman Sayuran (Balitsa / BSIP Sayuran)** — *Pedoman Teknis Budidaya & Pengenalan OPT Tomat, Kentang, Terung, Kacang Panjang, dan Pare* | Konteks budidaya hortikultura iklim tropis Indonesia (drainase musim hujan, mulsa, ajir, serta sanitasi gulma inang virus kuning). |
| **`PUSLITKOKA-PERKEBUNAN`** | **Pusat Penelitian Kopi dan Kakao Indonesia (Puslitkoka) & Balai Penelitian Tanaman Karet / Ditjen Perkebunan Kementan RI** — *Pedoman Budidaya Baik (GAP) & Pengendalian Penyakit Daun Karet/Kopi* | Panduan sanitasi kebun, pemeliharaan tajuk, dan pengelolaan bercak/gugur daun (*Colletotrichum*, *Leaf Spot*, *Leaf Desiccation*) pada tanaman karet (*Hevea brasiliensis*) dan kopi (*Coffea*). |

---

## 3. Catatan Penanganan Label Sumber Khusus (`UD-01` & `UD-03`)

Sesuai aturan proyek untuk **tidak mengubah kunci label asli model tanpa pemetaan terdokumentasi**, `configs/care_knowledge_base.yaml` mempertahankan **50 kunci string persis seperti output model Task 3** (`task3_class_mapping.json`) namun menormalkan nama tampilan Bahasa Indonesia (`display_name_id`):

- **Ejaan Sumber Tidak Baku (`UD-03`):**
  - `Healty leaf` → ditampilkan sebagai `"Daun Sehat (Label Sumber: Healty leaf)"` dengan panduan kategori `healthy`.
  - `Leaf curll` → ditampilkan sebagai `"Indikasi Daun Keriting (Label Sumber: Leaf curll)"`.
  - `Yelllow Mosaic virus` → ditampilkan sebagai `"Indikasi Virus Mosaik Kuning (Label Sumber: Yelllow Mosaic virus)"`.
- **Kelas Reliabilitas Rendah pada Evaluasi Stage 9 (`locked_test_f1 < 0.40`):**
  - `Dehydration / Under-watering + Over-watering / Root Rot Indication` (`F1 = 0.0000`)
  - `Dehydration / Under-watering + Sunburn (Solar Scorching)` (`F1 = 0.0000`)
  - `Mineral Deficiency (Chlorosis)` (`F1 = 0.0000`)
  - Ketiga kelas ini ditandai dengan `model_reliability_tier: low_abstain_recommended` agar pada **Tahap 11 (Pipeline Inferensi)** sistem secara otomatis mengarahkannya ke status konservatif `UNCERTAIN_DISEASE` alih-alih mengklaim diagnosis spesifik.
