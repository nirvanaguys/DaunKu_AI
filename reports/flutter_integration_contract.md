# Kontrak Integrasi & Rencana Perubahan Flutter (Tahap 13) — DaunKu AI ↔ `daunku_app`

> **Tanggal:** 2 Desember 2026  
> **Status:** Menunggu Persetujuan Pengguna (**Belum ada file `daunku_app/` yang diubah**)  
> **Sumber Inspeksi (`daunku_app`):**
> - `daunku_app/pubspec.yaml`
> - `daunku_app/lib/features/diagnosis/services/diagnosis_service.dart`
> - `daunku_app/lib/features/diagnosis/diagnosis_screen.dart`
> - `daunku_app/lib/features/diagnosis/screens/diagnosis_result_screen.dart`

---

## 1. Temuan Inspeksi `daunku_app` (Read-Only)

1. **Titik Integrasi Sudah Tersedia:**  
   `DiagnosisService` (`lib/features/diagnosis/services/diagnosis_service.dart`) sudah memisahkan pemanggilan AI ke metode khusus `_callAiService({String? imageUrl, Uint8List? imageBytes, required String category})` (baris 171–193) yang saat ini masih berupa *placeholder* 2 detik.
2. **Kompatibilitas Penuh dengan Tabel Supabase `diagnosis_history`:**  
   Model `DiagnosisResult` dan skema tabel `diagnosis_history` menggunakan 4 kolom inti hasil AI:
   - `plant_name` (`String?`)
   - `result_summary` (`String`)
   - `confidence` (`double?`)
   - `recommendation` (`String?`)  
   **Tidak diperlukan perubahan skema database maupun file `supabase_config.dart`.**
3. **Dependensi HTTP:**  
   `pubspec.yaml` saat ini baru mencantumkan `cupertino_icons`, `image_picker`, dan `supabase_flutter`. Untuk mengirim *multipart upload* (`POST /predict`) secara bersih dan lintas-platform (Android/iOS/Windows/Web), cukup menambahkan paket ringan `http: ^1.2.2` di `pubspec.yaml`.

---

## 2. Kontrak Pemetaan Respons API (`POST /predict` → `DiagnosisResult`)

Layanan FastAPI (`daunku_ai/src/daunku_ai/api/app.py`) mengembalikan JSON `InferenceResponse`. Pemetaannya ke 4 kolom `DiagnosisResult` dirancang agar **100% kompatibel dengan `DiagnosisResultScreen`, `DiagnosisHistoryScreen`, dan tabel `diagnosis_history`**:

| Field `DiagnosisResult` | Sumber dari JSON `POST /predict` (`daunku_ai`) | Perilaku per `result_state` |
| :--- | :--- | :--- |
| **`plant_name`** | `plant.label` *(jika `plant.is_confident == true`)* | Terisi nama spesies pada `HEALTHY`, `DISEASE_INDICATION`, `UNCERTAIN_DISEASE`, & `OUT_OF_PATHOLOGY_SCOPE`; `null` pada `SPECIES_UNCERTAIN`. |
| **`confidence`** | `disease.score` *(pada `DISEASE_INDICATION`)*, `condition.score` *(pada `HEALTHY`)*, atau `plant.score` *(pada state lain)* | Bernilai `0.0–1.0` (probabilitas terkalibrasi *Temperature Scaling*). `DiagnosisResultScreen` otomatis menampilkan badge **"Diagnosis Selesai"** dan persentase keyakinan ketika `confidence != null`. |
| **`result_summary`** | Gabungan terformat dari `care_recommendation.title_id`, `condition.label`, `care_recommendation.message_id`, `visual_symptoms`, & `similarity_warning` | Selalu informatif dalam Bahasa Indonesia untuk seluruh 5 state valid (`HEALTHY`, `DISEASE_INDICATION`, `UNCERTAIN_DISEASE`, `OUT_OF_PATHOLOGY_SCOPE`, `SPECIES_UNCERTAIN`) + menyertakan `disclaimer` visual. |
| **`recommendation`** | Gabungan terformat daftar `care_recommendation.care_actions`, `when_to_escalate`, & kode `source_refs` | Berisi langkah perawatan kultural aman (atau panduan foto/observasi ulang bila `SPECIES_UNCERTAIN` / `UNCERTAIN_DISEASE`). |

### Penanganan Kode Error HTTP dari FastAPI
- **`413` / `415` / `422` (`INVALID_INPUT`):** Melempar `ValidationException(validation.error_message)` agar pengguna mendapat pesan ramah di `SnackBar` tanpa merusak riwayat.
- **Server mati / Timeout (30 detik) / Gagal jaringan:** Melempar `NetworkException('Layanan AI tidak dapat dijangkau. Pastikan server DaunKu AI sedang berjalan.')`.
- **Konfigurasi Base URL (Tanpa Secret):**  
  Menggunakan `const String.fromEnvironment('DAUNKU_AI_BASE_URL', defaultValue: 'http://10.0.2.2:8000')` (default emulator Android; dapat diganti saat `flutter run --dart-define=DAUNKU_AI_BASE_URL=http://<IP_LAPTOP>:8000` untuk HP fisik atau `http://127.0.0.1:8000` untuk desktop/web).

---

## 3. Rencana Perubahan Minimal pada `daunku_app/` (Menunggu Persetujuan)

Agar dampak perubahan sangat minimal dan tidak mengganggu fitur lain (`auth`, `cart`, `checkout`, `marketplace`, `supabase`, `subscription`):

| No | File di `daunku_app/` | Jenis Perubahan | Ringkasan Perubahan |
| :-: | :--- | :---: | :--- |
| **1** | `pubspec.yaml` | Edit ringan | Menambahkan `http: ^1.2.2` di `dependencies`. |
| **2** | `lib/core/config/ai_config.dart` | File baru | Menyimpan `AiConfig.baseUrl` (via `--dart-define=DAUNKU_AI_BASE_URL`), `predictEndpoint`, & `requestTimeout = Duration(seconds: 30)`. |
| **3** | `lib/features/diagnosis/services/diagnosis_service.dart` | Edit terfokus | Mengganti placeholder `_callAiService(...)` dengan `http.MultipartRequest('POST', AiConfig.predictUri)` ke FastAPI `POST /predict`, memetakan JSON respons ke `plant_name`, `result_summary`, `confidence`, & `recommendation`, serta menangani error `413`/`415`/`422`/timeout. |

*(Catatan: `supabase_config.dart`, skema database, `diagnosis_screen.dart`, `diagnosis_result_screen.dart`, dan seluruh fitur lain **tidak diubah** agar alur aplikasi tetap stabil).*
