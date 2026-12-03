# Data
## Sumber
- Dataset: Medical Appointment No Shows  
- Tautan: [Medical Appointment No Shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments)
## Cara unduh
1. Unduh manual dari halaman Kaggle di atas (perlu login), ekstrak, lalu taruh file CSV di folder `data/`.  
2. Alternatif: Kaggle CLI. Token API **jangan pernah** di-commit (`kaggle.json` sudah ada di `.gitignore`).
Notebook mencari CSV pertama di folder ini, atau jalur dari variabel lingkungan `TTKI_DATA`.
## Provenance (isi saat mengunduh)
| Item | Isi |
| :---- | :---- |
| Nama file CSV | KaggleV2-May-2016.csv |
| Versi dataset di Kaggle | Version 5 |
| Tanggal unduh | 26 November 2026 |
| Lisensi (dari halaman Kaggle) | CC BY-NC-SA 4.0 |
| Jumlah baris dan kolom (hasil audit) | 110.527 baris, 14 kolom asli (110.521 baris setelah pembersihan) |
| Rentang tanggal janji temu (hasil audit) | 2016-04-29 sampai 2016-06-08 (27 hari berbeda) |

Kolom yang diharapkan

PatientId, AppointmentID, Gender, ScheduledDay, AppointmentDay, Age, Neighbourhood, Scholarship, Hipertension (atau Hypertension), Diabetes, Alcoholism, Handcap (atau Handicap), SMS\_received, No-show. Nama kolom dinormalisasi otomatis di `src/preprocessing.py`. Target: `No-show` \= Yes berarti pasien tidak hadir.
