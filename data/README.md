# Data

CSV **tidak** disimpan di repositori (ukuran dan lisensi). Unduh sendiri dari Kaggle.

## Sumber
- Dataset: Medical Appointment No Shows
- Tautan: https://www.kaggle.com/datasets/joniarroba/noshowappointments

## Cara unduh
1. Unduh manual dari halaman Kaggle di atas (perlu login), ekstrak, lalu taruh file CSV di folder `data/`.
2. Alternatif: Kaggle CLI. Token API **jangan pernah** di-commit (`kaggle.json` sudah ada di `.gitignore`).

Notebook mencari CSV pertama di folder ini, atau jalur dari variabel lingkungan `TTKI_DATA`.

## Provenance (isi saat mengunduh)
| Item | Isi |
|---|---|
| Nama file CSV | [isi] |
| Versi dataset di Kaggle | [isi] |
| Tanggal unduh | [isi] |
| Lisensi (dari halaman Kaggle) | [isi] |
| Jumlah baris dan kolom (hasil audit) | [isi] |
| Rentang tanggal janji temu (hasil audit) | [isi] |

## Kolom yang diharapkan
PatientId, AppointmentID, Gender, ScheduledDay, AppointmentDay, Age, Neighbourhood, Scholarship,
Hipertension (atau Hypertension), Diabetes, Alcoholism, Handcap (atau Handicap), SMS_received, No-show.
Nama kolom dinormalisasi otomatis di `src/preprocessing.py`. Target: `No-show` = Yes berarti pasien tidak hadir.
