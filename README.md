# TTKI P5: Prediksi Ketidakhadiran Pasien (Medical Appointment No-Show)

Proyek akhir Tata Tulis Karya Ilmiah (TTKI), Sarjana Terapan Teknik Informatika PENS, Semester 5.
Anggota: Nadina Nur Fadhilah, Najwa Azzahra Putri

## Pertanyaan penelitian
Apakah optimasi threshold dan kalibrasi probabilitas meningkatkan kualitas prioritisasi pasien
berisiko no-show pada kapasitas pengingat 10%?

(Rumusan final dan kandidat research gap ada di proposal. RQ dapat dipertajam setelah literatur dibaca penuh.)

## Status
- [x] Kerangka repositori, kode audit, baseline, dan Skenario A, B, C
- [x] Kode diuji dengan data sintetis (`python -m unittest discover -s tests`)
- [x] Audit dan baseline dijalankan pada CSV Kaggle asli (Minggu 2); hasil di `results/`
- [x] Skenario A, B, C dijalankan; validation di `metrics_validation.csv`, test di `metrics_test.csv` (Minggu 3)
- [ ] Penulisan paper (Minggu 4)

## Alur
```mermaid
flowchart TD
 A[Topik dan literatur] --> B[Research gap dan RQ]
 B --> C[Audit dataset Kaggle dan GitHub]
 C --> D[Reproduksi baseline dan eksperimen]
 D --> E[Evaluasi dan penulisan IMRAD]
 E --> F[Peer review dan rilis GitHub]
```

## Struktur
```
README.md
requirements.txt
environment-freeze.txt        # dibuat notebook 02 (atau pip freeze)
data/README.md                # tautan Kaggle dan provenance; CSV tidak di-commit
notebooks/01_audit_dataset.ipynb
notebooks/02_baseline.ipynb
notebooks/03_experiment.ipynb
src/preprocessing.py          # muat, audit, bersihkan, fitur, split kronologis, pipeline
src/evaluation.py             # metrik ranking, kalibrasi, threshold
src/experiment.py             # baseline dan Skenario A, B, C
tests/                        # smoke test dengan data sintetis
results/                      # CSV metrik (dibuat oleh notebook)
figures/
references/literature_matrix.csv
paper/
```

## Cara menjalankan (Windows, PowerShell)
```
git clone <URL_REPO_KELOMPOK>
cd <NAMA_FOLDER>
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pip freeze > environment-freeze.txt
python -m unittest discover -s tests
jupyter lab
```
Linux/macOS: ganti baris aktivasi dengan `source .venv/bin/activate`.

Taruh CSV Kaggle di `data/` (lihat `data/README.md`), lalu jalankan notebook berurutan:
1. `01_audit_dataset.ipynb`: audit, pembersihan, cek kelayakan split kronologis
2. `02_baseline.ipynb`: baseline pada validation
3. `03_experiment.ipynb`: Skenario A, B, C

## Menjalankan di Google Colab (via Google Drive)
1. Ekstrak zip di komputer. Pastikan folder yang diunggah adalah yang berisi `README.md` dan folder `src`.
2. Unggah folder itu ke Google Drive (My Drive), sehingga lokasinya `MyDrive/ttki-p5-noshow`.
3. Taruh CSV Kaggle di `ttki-p5-noshow/data/` di Drive.
4. Di Drive, klik kanan `notebooks/01_audit_dataset.ipynb`, pilih **Open with > Google Colaboratory**.
5. Jalankan sel dari atas dengan Shift+Enter. Sel pertama meminta izin akses Google Drive; izinkan.
6. Hasil (`results/`, `figures/`) tersimpan langsung di Drive. Colab sudah memasang paket yang dibutuhkan
   (numpy, pandas, scipy, scikit-learn, matplotlib). Notebook 02 menulis `environment-freeze.txt` berisi versinya.

## Desain eksperimen
- **Target:** `No-show` = Yes (pasien tidak hadir) adalah kelas positif.
- **Fitur:** umur, lead_days, hari dan jam, jenis kelamin, beasiswa, hipertensi, diabetes, alkoholisme, handicap,
  SMS_received, neighbourhood. **ID pasien dan ID janji tidak dipakai.**
- **Split kronologis** menurut tanggal janji temu (default 60/20/20, satu hari tidak dipecah): train, validation, test.
  Scaler dan encoder hanya di-fit pada train (di dalam Pipeline).
- **Baseline:** Logistic Regression dan Random Forest (300 pohon), threshold 0,5, tanpa class weighting.
- **Skenario A:** threshold dituning di validation (memaksimalkan F1).
- **Skenario B:** kalibrasi Platt dan isotonic, dipelajari di validation.
- **Skenario C:** pilih 10% skor tertinggi (simulasi outreach).
- **Metrik:** PR-AUC, precision@10%, recall@10%, Brier, ECE, calibration-in-the-large, calibration slope.
- **Seed:** 42 (`src/preprocessing.py`).

### Catatan metodologis
- Test dievaluasi **sekali** (`FINAL_TEST = True` di notebook 03) setelah desain dibekukan.
- Baris validation untuk Skenario A dan B bersifat optimistis (threshold dan kalibrator dipelajari di data yang sama);
  ditandai kolom `tuned_on_eval_split`.
- Kalibrasi monotonik (Platt) tidak mengubah urutan skor, jadi precision@10% dan recall@10% tidak berubah;
  dampaknya terlihat pada Brier, ECE, dan kurva kalibrasi. Isotonic dapat menghasilkan skor seri (`n_tied_at_cutoff_10`).
- Threshold dan kalibrasi memakai validation yang sama. Bila rentang waktu cukup, pertimbangkan memisahkannya.
- `SMS_received` bersifat observasional: jangan menyimpulkan dampak kausal SMS.

## Atribusi dan integritas
- Dataset: Medical Appointment No Shows, Kaggle (joniarroba). Lisensi: [isi].
- Literatur: lihat `references/literature_matrix.csv`.
- Penggunaan bantuan AI: kode awal repositori dan proposal dibuat dengan bantuan Claude (Anthropic),
  lalu diuji dengan data sintetis. [Sesuaikan dengan kebijakan kelas; semua hasil wajib diverifikasi anggota.]
- Jangan meng-commit token Kaggle, kredensial, atau CSV besar.

## Lisensi kode
[Pilih lisensi, mis. MIT, lalu tambahkan file LICENSE]

## Desain dibekukan
Tanggal pembekuan: 3 Desember 2026.
Desain berikut ditetapkan sebelum data test dievaluasi dan tidak diubah setelahnya.
- Data: KaggleV2-May-2016.csv; setelah pembersihan 110.521 baris.
- Split kronologis berdasarkan tanggal janji temu, 60/20/20: train 2016-04-29 s.d. 2016-05-20; validation 2016-05-24 s.d. 2016-06-01; test 2016-06-02 s.d. 2016-06-08.
- Fitur: umur, lead_days, hari dan jam, jenis kelamin, beasiswa, hipertensi, diabetes, alkoholisme, handicap, SMS_received, neighbourhood. ID pasien dan ID janji tidak dipakai.
- Model: Logistic Regression dan Random Forest (300 pohon), seed 42, tanpa class weighting.
- Skenario A: threshold dituning di validation (memaksimalkan F1). Skenario B: kalibrasi Platt dan isotonic, dipelajari di validation. Skenario C: pilih 10% skor tertinggi.
- Metrik utama: PR-AUC, precision@10%, recall@10%, Brier score, ECE.
- Data test dievaluasi satu kali.

## Kontrol leakage
Sudah diterapkan:
- ID pasien dan ID janji tidak dipakai sebagai fitur.
- Scaler dan encoder hanya di-fit pada data train (di dalam Pipeline).
- Threshold dan kalibrator hanya dipelajari di data validation.
- Split kronologis; data test dievaluasi satu kali untuk hasil akhir.

Keterbatasan yang diketahui (tidak diperbaiki, dilaporkan di paper):
- Pasien yang sama (24.379 dari 62.299 pasien punya lebih dari satu janji temu) dapat muncul di train dan test.
- 635 baris duplikat bila ID diabaikan tidak dibuang.
- Proporsi no-show bergeser antar split (21,09%, 19,06%, 18,51%) dan setiap split hanya beberapa hari.

## Log run test
- Tanggal run test pertama: 3 Desember 2026
- Tanggal run ulang untuk membuat gambar kalibrasi test: 10 Desember 2026
- Jumlah run test: 2
- Catatan: Run ulang dilakukan hanya untuk membuat gambar kalibrasi test, tanpa mengubah kode, fitur, split, threshold, atau seed (42). Nilai di metrics_test.csv sama dengan run sebelumnya.
