# Analisis Tuberkulosis (TBC) dengan Pendekatan Big Data (PySpark)

Proyek mata kuliah **Biomedik** (Teknologi Informasi). Capaian pembelajaran: *mampu menganalisis permasalahan di bidang biomedik yang kompleks.*

Proyek ini membangun **pipeline data end-to-end berbasis Apache Spark** pada data surveilans TBC resmi WHO (notifikasi kasus, hasil pengobatan, estimasi beban penyakit), lalu menjawab tujuh pertanyaan analisis dengan fokus pada **Indonesia** (peringkat 2 dunia dalam jumlah kasus TBC).

> **Jujur soal "big data":** dataset ini hanya ±5 MB (puluhan ribu baris). Nilai "big data"-nya ada pada **desain**: skema lebar (216 kolom, jarang terisi), definisi yang berubah antar tahun, tiga tabel heterogen, dan pipeline Spark (Parquet, partisi, window function, Spark SQL, MLlib) yang kodenya sama jika data membesar (lihat bagian 7 dan 9).

## 1. Pemetaan ke capaian pembelajaran

| Kemampuan "menganalisis masalah kompleks" | Di mana terlihat dalam proyek |
|---|---|
| Mendefinisikan & memecah masalah | 7 pertanyaan analisis (RQ1-RQ7), tiap RQ = satu fungsi di `src/gold.py` |
| Menelaah kualitas & bias data | `src/silver.py` → `outputs/tables/dq_report.csv` (14 pemeriksaan), panel seimbang, patahan definisi 2013/2020 |
| Memilih metode yang tepat | Rata-rata **berbobot** vs sederhana (RQ4), split **temporal** + baseline jujur (ML-2) |
| Menafsirkan secara kritis | `outputs/RESULTS.md`: tiap temuan disertai catatan tafsir & keterbatasan; analisis sensitivitas vintage estimasi (RQ7) |
| Menarik rekomendasi/kesimpulan | Bagian 5 di bawah + `RESULTS.md` |

## 2. Pertanyaan analisis

| RQ | Pertanyaan | Teknik utama |
|---|---|---|
| RQ1 | Bagaimana tren notifikasi global/regional dan pemulihan pasca-COVID? | Agregasi, `lag`, indeks 2019=100, **panel seimbang** |
| RQ2 | Di mana posisi Indonesia (peringkat, pangsa, ASEAN)? | **Spark SQL** window (`RANK`, pangsa kumulatif) |
| RQ3 | Siapa yang terdampak (usia × jenis kelamin)? | Harmonisasi pita usia, *unpivot* (`stack`) ke tabel panjang, persentil |
| RQ4 | Seberapa baik hasil pengobatan? Apakah rata-rata sederhana menyesatkan? | Agregasi berbobot kohort vs rata-rata per negara |
| RQ5 | Kaskade TBC resistan obat (RR/MDR): terdiagnosis vs diobati | Harmonisasi definisi 2020, rasio kaskade, peringkat selisih |
| RQ6 | Kaskade TB-HIV & konfirmasi bakteriologis | Rasio berpenyebut konsisten, pembatasan nilai tak wajar |
| RQ7 | Kesenjangan deteksi & tren 1990-2013 | Join estimasi × notifikasi, validasi silang dengan CDR WHO, sensitivitas vintage |
| ML-1 | Pengelompokan profil program negara | KMeans (MLlib), pemilihan k via silhouette |
| ML-2 | Faktor terkait keberhasilan pengobatan | RandomForest (MLlib), uji temporal, 3 baseline |

## 3. Data

| Tabel | Isi | Cakupan | File lokal |
|---|---|---|---|
| Notifikasi | kasus dinotifikasi, usia×jenis kelamin, HIV, TBC-RR (216 kolom) | 1980-2024 | `tb_notifications.csv` |
| Hasil pengobatan | kohort & hasil (sukses/gagal/meninggal/putus) per jenis kohort | 1994-2023 | `tb_outcomes.csv` |
| Estimasi beban | insidensi, mortalitas, prevalensi, CDR (vintage lama) | 1990-2013 | `tb_burden_1990_2013.csv` |

**Asal data.** Format kolomnya adalah unduhan CSV resmi **WHO Global TB Programme**. Karena domain WHO tidak dapat diakses dari lingkungan pengembangan saya, `download_data.py` secara default mengambil **salinan (mirror) berkas CSV tersebut di GitHub**:
`Elvis-1104/Tuberculosis_Analysis_2013-2024` (notifikasi & hasil pengobatan) dan `The-Vheed/African-Tuberculosis-Data-Analysis` (estimasi 1990-2013). Checksum SHA-256 dicatat di `data/raw/MANIFEST.json`.

- Untuk laporan akhir, **sebaiknya unduh ulang dari sumber resmi** (`python -m src.download_data --source who --force`; jalur ini belum saya uji dari sandbox dan skema akan divalidasi otomatis di tahap bronze) dan periksa ketentuan penggunaan data WHO.
- Portal data WHO: <https://www.who.int/teams/global-tuberculosis-programme/data> · kamus data: <https://extranet.who.int/tme/generateCSV.asp?ds=dictionary>

## 4. Arsitektur

```
 CSV WHO ──► BRONZE ───────► SILVER ────────────────► GOLD ────────► ML ──► Figure + RESULTS.md
 (raw/)     Parquet setia    bersih + harmonisasi      tabel RQ1-RQ7    KMeans
            sumber           dim_country               (SQL/DataFrame   RandomForest
            + metadata       fact_notifications         + window)
                             fact_notif_agesex (tidy, partisi tahun)
                             fact_outcomes (tidy, per jenis kohort)
                             fact_burden
                             + audit kualitas data (dq_*.csv)
```

Struktur folder:

```
tbc-bigdata/
├── run_pipeline.py          # orkestrator (pilih tahap dengan --stages)
├── config.py                # path, sumber data, parameter analisis
├── src/
│   ├── download_data.py     # unduh + checksum
│   ├── bronze.py            # CSV -> Parquet (validasi skema)
│   ├── transforms.py        # fungsi transformasi murni (diuji unit)
│   ├── silver.py            # pembersihan, dimensi-fakta, audit DQ
│   ├── gold.py              # analisis RQ1-RQ7
│   ├── ml.py                # KMeans & RandomForest (MLlib)
│   ├── visualize.py         # 14 gambar
│   └── report.py            # RESULTS.md otomatis
├── tests/test_transforms.py # 7 unit test
├── data/{raw,lake}/         # dibuat saat dijalankan
└── outputs/{figures,tables,RESULTS.md}
```

## 5. Cara menjalankan

**Prasyarat:** Python 3.10+, **Java 17 atau 21** (`java -version`), RAM ≥ 3 GB. Diuji: Python 3.12, OpenJDK 21, PySpark 4.3.

```bash
pip install -r requirements.txt
python run_pipeline.py                      # semua tahap, ±3 menit pada 1 core
python run_pipeline.py --stages gold ml     # hanya tahap tertentu
pytest -q                                   # unit test
```

Hasil: `outputs/figures/*.png`, `outputs/tables/*.csv`, dan ringkasan temuan di **`outputs/RESULTS.md`**.

## 6. Ringkasan temuan (angka dari `RESULTS.md`)

- **Pandemi:** notifikasi global turun **18,1%** pada 2020 (panel seimbang 179 negara), lalu pada 2024 mencapai **117%** dari level 2019. Pemulihan tidak merata (AFR indeks 138, EUR 74).
- **Indonesia:** peringkat 2 notifikasi dunia sejak 2022; 2024 = 839.018 kasus (**10,1%** dari total dinotifikasi). Pangsa naik dari 5,7% (2013).
- **Demografi:** porsi kasus anak **16,5%** (median dunia 4,9%; persentil ke-97).
- **Pengobatan:** sukses kohort 2023 Indonesia **85,6%** vs global 88,4%, tetapi putus berobat **8,3%** vs 4,0%.
- **Jebakan agregasi:** rata-rata sederhana per negara (78,5%) vs berbobot kohort (88,4%) berbeda **10 poin**.
- **TBC resistan obat:** pasien terkonfirmasi yang memulai pengobatan di Indonesia naik dari **48%** (2019) menjadi **84%** (2024); global 90%.
- **TB-HIV:** cakupan ART pada TBC-HIV+ Indonesia **54%** vs global 92% (2024).
- **ML:** struktur klaster negara lemah (silhouette 0,23); Random Forest (R² 0,35) mengalahkan baseline wilayah (0,11) tetapi **kalah jauh dari baseline "nilai tahun lalu" (0,75)**: kinerja masa lalu negara lebih prediktif daripada indikator program.

Temuan metodologis yang penting untuk dipresentasikan:
1. **Vintage estimasi menentukan kesimpulan.** Pada file 2013, Indonesia "terdeteksi 71%" (estimasi 460 rb). WHO kemudian merevisi estimasi menjadi ±1 juta setelah survei prevalensi nasional 2013-2014, sehingga notifikasi 2014 hanya setara ±32%. Gap analysis harus selalu menyebut vintage estimasi.
2. **Wilayah WHO Indonesia berbeda antar-file** (SEA pada file estimasi lama, WPR pada file notifikasi terbaru); satu-satunya negara dengan perbedaan ini. Dipakai: wilayah dari file terbaru.
3. **Notifikasi ≠ insidensi.** Kenaikan notifikasi pasca-2022 dapat berarti penemuan kasus aktif yang lebih baik.

## 7. Keputusan desain (untuk ditanyakan dosen)

- **Mengapa Spark untuk data sekecil ini?** Untuk mendemonstrasikan arsitektur yang skalabel. Pada ukuran ini pandas hampir pasti cukup (dan kemungkinan lebih cepat; ini belum saya ukur di proyek ini, lihat usulan benchmark di bagian 9). Kode yang sama berjalan di klaster dengan mengganti `SPARK_MASTER` dan sumber data.
- **Medallion (bronze/silver/gold):** memisahkan data mentah, data bersih, dan tabel analitik sehingga perubahan definisi WHO cukup ditangani di silver.
- **Parquet + partisi tahun** pada tabel usia-jenis kelamin: menunjukkan *partition pruning*; tabel lain tidak dipartisi karena kecil (menghindari *small-files problem*).
- **ANSI mode Spark 4:** pembagian nol dan cast gagal melempar error. Dipakai `try_divide`/`try_cast` (diuji di `tests/`).
- **Panel seimbang:** jumlah negara pelapor berubah tiap tahun (205→197), sehingga tren global dibandingkan pada 179 negara yang melapor di semua tahun.
- **Validasi:** hasil Spark dicocokkan dengan perhitungan pandas independen dari CSV mentah; rasio `notifikasi/estimasi` hasil join cocok dengan kolom CDR resmi WHO (mis. India 59,2% vs 58%).
- **ML jujur:** split temporal (bukan acak), baseline wajib, tanpa klaim kausal.

## 8. Keterbatasan

Lihat bagian *Keterbatasan* di `outputs/RESULTS.md`. Poin utama: notifikasi bukan insidensi; file estimasi berhenti di 2013; 2024 belum dilaporkan semua negara; hasil pengobatan RR/MDR tertinggal 1-2 tahun; pengelompokan & model bersifat eksploratif.

## 9. Pengembangan lanjutan (pilih sesuai waktu)

1. **Ganti file estimasi** dengan estimasi WHO terbaru (unduhan `ds=estimates`, kolom `e_inc_100k`, `e_mort_100k`, `c_cdr`, dst.) agar RQ7 mencakup 2000-2024; tambahkan mapping kolom di `silver.build_fact_burden`.
2. **Skalabilitas nyata:** replikasi data sintetis 10⁷-10⁸ baris, bandingkan waktu pandas vs Spark untuk menemukan titik silang.
3. **Peramalan** notifikasi Indonesia (mis. Prophet/ARIMA) dengan skenario target eliminasi.
4. **Dashboard** interaktif (Streamlit/Plotly) di atas tabel Gold.
5. **Data tingkat provinsi** dari Kemenkes (SITB) bila dapat diakses, untuk analisis spasial di Indonesia.

## 10. Referensi

Data & laporan
1. World Health Organization. *Global Tuberculosis Report 2025.* <https://www.who.int/teams/global-tuberculosis-programme/tb-reports/global-tuberculosis-report-2025>
2. World Health Organization. *Tuberculosis data* (unduhan CSV & data dictionary). <https://www.who.int/teams/global-tuberculosis-programme/data>
3. World Health Organization. *Global Tuberculosis Report 2015* (revisi estimasi insidensi Indonesia berdasarkan survei prevalensi nasional 2013-2014). <https://www.who.int/tb/publications/global_report/en/>
4. Kementerian Kesehatan RI / Balitbangkes. *Survei Prevalensi TB Indonesia 2013-2014.*
5. Mirror CSV: <https://github.com/Elvis-1104/Tuberculosis_Analysis_2013-2024> ; <https://github.com/The-Vheed/African-Tuberculosis-Data-Analysis>

Metode & teknologi
6. Zaharia, M. et al. (2016). Apache Spark: a unified engine for big data processing. *Communications of the ACM*, 59(11), 56-65. doi:10.1145/2934664
7. Apache Spark Documentation (SQL, ANSI compliance, MLlib). <https://spark.apache.org/docs/latest/>
8. Databricks. *Medallion Architecture.* <https://www.databricks.com/glossary/medallion-architecture>
9. Wickham, H. (2014). Tidy Data. *Journal of Statistical Software*, 59(10). doi:10.18637/jss.v059.i10
10. Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53-65.
11. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5-32.

> Periksa kembali setiap referensi dan sesuaikan format kutipan dengan gaya yang diminta dosen sebelum dikumpulkan.
