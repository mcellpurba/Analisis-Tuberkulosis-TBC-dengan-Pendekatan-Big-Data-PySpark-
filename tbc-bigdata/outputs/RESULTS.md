# Hasil Analisis: TBC dengan Pendekatan Big Data (PySpark)

_Dibangkitkan otomatis oleh `src/report.py` pada 2026-11-14 11:39. Seluruh angka dihitung dari tabel Gold di `outputs/tables/`._

**Sumber data (checksum di `data/raw/MANIFEST.json`):** notifications: `tb_notifications.csv` (3.0 MB); outcomes: `tb_outcomes.csv` (1.0 MB); burden: `tb_burden_1990_2013.csv` (1.0 MB)

## 0. Kualitas data

| check | table | n_rows | n_violations | severity |
|---|---|---|---|---|
| duplikat kunci | fact_notifications | 9567 | 0 | error |
| duplikat kunci | fact_outcomes | 6158 | 0 | error |
| duplikat kunci | fact_burden | 5120 | 0 | error |
| duplikat kunci | fact_notif_agesex | 32756 | 0 | error |
| nilai negatif | fact_notifications | 9567 | 0 | error |
| sukses > kohort | fact_outcomes | 6158 | 0 | error |
| jumlah hasil > kohort | fact_outcomes | 6158 | 0 | error |
| kohort = 0 (dibuang) | fact_outcomes | 6158 | 61 | info |
| HIV diuji > kasus dinotifikasi | fact_notifications | 1812 | 49 | warning |
| HIV positif > diuji | fact_notifications | 1839 | 0 | error |
| rasio kasus usia-sex / total notifikasi (P10|P50|P90) | fact_notif_agesex | 2367 | 145 | warning |
| wilayah WHO beda antar-vintage (file estimasi vs notifikasi) | dim_country | 217 | 1 | warning |
| patahan definisi 2013 (new_sp -> newrel) | bronze.notifications | 9567 | 3902 | info |
| 30 negara notifikasi terbesar (2023) tanpa data 2024 | fact_notifications | 30 | 0 | warning |

> Temuan: negara: IDN (SEA->WPR). Dipakai: wilayah dari file notifikasi (terbaru)

## RQ1. Tren dan pemulihan pasca-COVID

- Panel seimbang (179 negara melapor setiap tahun): notifikasi turun **18,1%** pada 2020 (dari 7.096.796 ke 5.815.079).
- Pada 2024 notifikasi mencapai **117,2%** dari level 2019 (seperti dilaporkan, semua negara: 8.329.390 kasus dari 197 negara).
- Pemulihan sangat tidak merata: tertinggi **AFR** (indeks 138), terendah **EUR** (indeks 74).
- Catatan tafsir: kenaikan notifikasi di atas 2019 dapat mencerminkan perbaikan penemuan kasus (deteksi), bukan semata kenaikan insidensi. Dataset notifikasi tidak dapat membedakan keduanya.

## RQ2. Posisi Indonesia

- 2024: Indonesia peringkat **2** dunia dalam notifikasi (839.018 kasus; **10,1%** dari total yang dinotifikasi).
- Peringkat 3 sampai 2021, naik ke peringkat 2 sejak **2022**; pangsa naik dari 5,7% (2013) menjadi 10,1%.
- 8 negara teratas menyumbang 71,0% notifikasi tahun 2024.
- Di ASEAN+Timor-Leste, Indonesia = **47,6%** dari notifikasi kawasan; indeks notifikasi (2019=100) turun ke 69 pada 2020 lalu naik ke 150.

## RQ3. Siapa yang terdampak (usia & jenis kelamin)

- Porsi kasus anak 0-14 tahun: **16,5%** vs median dunia 4,9% (persentil ke-97 dari 146 negara).
- Rasio laki:perempuan (15+): **1,4** vs median dunia 1,8; Indonesia relatif lebih seimbang antar jenis kelamin daripada kebanyakan negara.

## RQ4. Hasil pengobatan

- Kohort 2023, TBC baru+kambuh: sukses global **88,4%**; Indonesia **85,6%** (putus berobat 8,3% vs global 4,0%).
- **Jebakan agregasi:** rata-rata sederhana tingkat per negara = 78,5% sedangkan rata-rata berbobot kohort = 88,4% (selisih 10,0 poin). Banyak negara berkohort kecil memiliki tingkat sukses lebih rendah, tetapi dalam rata-rata sederhana tiap negara berbobot sama.
- TBC-RR/MDR kohort 2022: sukses global 71,4%; Indonesia 59,0%.

## RQ5. Kaskade TBC resistan obat (RR/MDR)

- 2024: global 89,7% pasien TBC-RR terkonfirmasi memulai pengobatan. Indonesia: **84,2%** (9.421 dari 11.189), naik dari 48,3% pada 2019.
- Tiga negara dengan selisih absolut terbesar (terkonfirmasi - diobati): India (5.784), Russian Federation (3.583), Indonesia (1.768).

## RQ6. Kaskade TB-HIV dan kualitas diagnosis

- 2024: cakupan tes HIV pasien TBC Indonesia **69,3%** vs global 80,7%; cakupan ART pada TBC-HIV+ **54,0%** vs global 91,5%.
- Proporsi kasus paru baru yang terkonfirmasi bakteriologis: Indonesia **54,3%** vs global 63,5%.

## RQ7. Beban jangka panjang dan kesenjangan deteksi (estimasi WHO vintage 2013)

- Global 1990->2013: insidensi 151,5 -> 125,6 per 100 rb; mortalitas (HIV-negatif) 28,8 -> 15,0 per 100 rb (-47,8%).
- Kesenjangan deteksi 2013: Indonesia peringkat **6** (estimasi 460.000, dinotifikasi 325.582, terdeteksi 70,8%). Tiga terbesar: India (26,5% dari total kesenjangan), Nigeria (15,3% dari total kesenjangan), Pakistan (6,5% dari total kesenjangan).
- **Analisis sensitivitas (vintage estimasi):** estimasi insidensi Indonesia pada file ini (460.000) kemudian direvisi WHO menjadi sekitar 1.000.000 setelah survei prevalensi nasional 2013-2014 (WHO Global TB Report 2015). Dengan estimasi revisi, notifikasi 2014 (322.806) hanya setara **32,3%** dari estimasi, bukan 70,8%. Kesimpulan tentang 'kesenjangan deteksi' sangat bergantung pada vintage estimasi; untuk analisis terkini gunakan file estimasi WHO terbaru (lihat README).

## ML-1. Klaster profil program negara (2022, KMeans k=5)

| cluster | label | n_countries | success_pct | lost_pct | died_pct | not_eval_pct | labconf_share_pct | hiv_test_cov_pct | child_share_pct |
|---|---|---|---|---|---|---|---|---|---|
| 0 | K0: porsi kasus anak ↑ & konfirmasi bakteriologis ↓ | 24 | 85.9 | 4.4 | 3.5 | 5.5 | 52.2 | 76.4 | 18.8 |
| 1 | K1: porsi laki-laki ↓ & keberhasilan pengobatan ↑ | 44 | 87.4 | 3.7 | 4.7 | 3.0 | 76.5 | 82.3 | 6.9 |
| 2 | K2: kohort tidak dievaluasi ↑ & cakupan tes HIV ↓ | 17 | 54.7 | 3.7 | 6.6 | 34.4 | 79.5 | 32.8 | 3.6 |
| 3 | K3: putus berobat ↑ & porsi laki-laki ↑ | 22 | 71.7 | 14.6 | 8.4 | 4.8 | 81.3 | 85.7 | 4.2 |
| 4 | K4: porsi laki-laki ↑ & kematian selama pengobatan ↑ | 57 | 81.9 | 3.8 | 8.1 | 4.9 | 84.0 | 92.1 | 3.7 |

- Indonesia masuk **K0: porsi kasus anak ↑ & konfirmasi bakteriologis ↓** (klaster 0), bersama: PHL, PAK, MMR, MOZ, TZA, UGA, KEN, PRK.
- **Kekuatan struktur klaster lemah**: silhouette = 0.23 (nilai di bawah 0,25 berarti pemisahan tidak tegas). Klaster dibaca sebagai pengelompokan deskriptif, bukan tipe yang tegas.

## ML-2. Prediksi keberhasilan pengobatan (uji temporal 2021-2023)

| model | rmse | mae | r2 | n_test |
|---|---|---|---|---|
| Rata-rata global (baseline) | 14.9 | 10.477 | -0.001 | 495 |
| Rata-rata wilayah WHO (baseline) | 14.035 | 9.79 | 0.112 | 495 |
| Persistensi: nilai tahun sebelumnya (baseline) | 7.375 | 3.591 | 0.755 | 495 |
| Random Forest | 11.999 | 7.842 | 0.351 | 495 |

- Random Forest (R²=0.35) mengalahkan baseline wilayah (R²=0.11) sehingga indikator program memuat informasi tambahan, tetapi **kalah jauh dari baseline persistensi** (R²=0.75): kinerja negara tahun lalu jauh lebih prediktif daripada fitur program. Faktor penentu utama kemungkinan berada di luar dataset notifikasi (kapasitas sistem kesehatan, pendanaan, kualitas pencatatan).
- Fitur teratas (impurity importance): log_cohort, hiv_pos_pct, child_share_pct. Importance berbasis impurity cenderung menguntungkan fitur kontinu; tafsirkan sebagai asosiasi, bukan sebab-akibat.

## Keterbatasan

- Notifikasi (kasus yang dilaporkan) bukan insidensi sebenarnya; perubahan notifikasi dapat berarti perubahan deteksi.
- File estimasi beban penyakit di proyek ini berhenti di 2013 (vintage lama); estimasi WHO terbaru berbeda signifikan (contoh Indonesia).
- Tahun 2024 memiliki lebih sedikit negara yang melapor; analisis tren memakai panel seimbang untuk mengendalikan bias ini.
- Definisi WHO berubah (2013: new_sp -> newrel; 2020: TBC-RR dipecah nfqr/fqr); harmonisasi dilakukan di silver dan diuji unit.
- Hasil pengobatan TBC-RR terlambat satu-dua tahun dibanding TBC peka obat; kohort terbaru belum tersedia.
- Data ditarik dari mirror GitHub berkas CSV WHO; untuk publikasi, unduh ulang dari portal WHO dan periksa lisensi/ketentuan penggunaan.
- Analisis ML bersifat eksploratif dengan n kecil (~160-190 negara); tidak ada klaim kausal.
