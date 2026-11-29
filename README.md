# PROPOSAL MACHINE LEARNING - DATA SCIENCE

## INFORMASI PROYEK

| Komponen | Keterangan |
| :--- | :--- |
| **Judul Proyek** | Perbandingan Kinerja Naive Baseline, XGBoost, dan Long Short-Term Memory (LSTM) dalam Prediksi Jumlah Kasus Demam Berdarah Dengue (DBD) Berdasarkan Faktor Meteorologi di DKI Jakarta (2010-2024) |
| **Kelompok / Kelas** | Kelompok 8 / TRPL 5B |
| **Nama Mahasiswa** | 1. Habib Hajid Taqiuddin (NIM: 244311043)<br>2. Achmad Alvin Al Falah (NIM: 244311031) |
| **Program Studi** | Teknologi Rekayasa Perangkat Lunak (TRPL) |
| **Mata Kuliah** | Data Science |
| **Dosen Pengampu** | Gus Nanang Syaifuddiin, S.Kom., M.Kom. |
| **Tahun Akademik** | 2026/2027, Semester Gasal (Semester 5) |
| **Link Repository GitHub** | https://github.com/AchmadAlvin/dataScience_kelompok_8 |
| **SDG yang Dipilih** | SDG 3: Kehidupan Sehat dan Sejahtera (Good Health and Well-being) |
| **Target SDG Relevan** | Target 3.3: Mengakhiri epidemi AIDS, tuberkulosis, malaria, dan penyakit tropis terabaikan serta memerangi hepatitis, penyakit yang ditularkan melalui air, dan penyakit menular lainnya. |

---

## BAB I. PENDAHULUAN

### 1.1 Latar Belakang

Demam Berdarah Dengue (DBD) merupakan salah satu penyakit menular yang masih menjadi masalah kesehatan masyarakat di Indonesia. Penyakit ini disebabkan oleh virus dengue yang ditularkan melalui gigitan nyamuk Aedes aegypti. Perkembangbiakan nyamuk dan penularan virus sangat dipengaruhi oleh kondisi lingkungan serta dinamika cuaca. Curah hujan yang tinggi menyebabkan timbulnya genangan air sebagai tempat perindukan jentik, sementara suhu udara dan kelembapan memengaruhi laju metabolisme nyamuk serta masa inkubasi virus di dalam tubuh vektor. Oleh karena itu, data cuaca historis dapat dimanfaatkan untuk menganalisis pola dan memprediksi fluktuasi jumlah kasus DBD.

Penelitian sebelumnya oleh Syahbani dan Sukendra (2020) mengenai peramalan kasus DBD di Kota Magelang menunjukkan bahwa curah hujan memiliki hubungan yang signifikan dengan angka kejadian DBD (p-value = 0,001). Namun, penelitian tersebut hanya menggunakan variabel tunggal curah hujan, sehingga belum mencakup pengaruh faktor cuaca lain seperti suhu dan kelembapan secara bersamaan.

Kajian lain oleh Tarmana (2014) di DKI Jakarta menunjukkan bahwa kenaikan suhu dan perubahan pola hujan berpotensi meningkatkan risiko kejadian DBD. Selain itu, Ichwani dan Wibawa (2019) memodelkan angka kasus DBD di Kecamatan Tembalang menggunakan metode Extreme Learning Machine (ELM) dengan input suhu, kelembapan, dan curah hujan. Hasil kedua studi tersebut mengindikasikan bahwa penggunaan beberapa variabel cuaca sekaligus memberikan informasi prediktif yang lebih baik dibandingkan variabel tunggal.

Meskipun demikian, terdapat beberapa hal yang perlu dikembangkan lebih lanjut. Pertama, sebagian besar studi terdahulu berfokus pada satu metode saja tanpa membandingkan beberapa model secara langsung pada data yang sama. Kedua, belum banyak kajian yang membandingkan performa model acuan dasar peramalan waktu (Naive Baseline), algoritma ensemble pohon (XGBoost), dan jaringan saraf tiruan untuk deret waktu (LSTM) dengan rentang observasi jangka panjang di DKI Jakarta. Ketiga, pengaruh cuaca terhadap jumlah kasus DBD memiliki jeda waktu (time lag) antara 1 hingga 2 bulan akibat siklus metamorfosis nyamuk, masa inkubasi virus, dan keterlambatan pelaporan klinis. Oleh karena itu, rekayasa fitur jeda waktu perlu diterapkan untuk menguji pengaruhnya terhadap akurasi model.

Berdasarkan permasalahan tersebut, penelitian ini bertujuan untuk membandingkan kinerja tiga model, yaitu Naive Baseline (Persistence Model), XGBoost, dan Long Short-Term Memory (LSTM), dalam memprediksi jumlah kasus DBD bulanan di DKI Jakarta menggunakan integrasi data OpenDengue dan BMKG periode Januari 2010 sampai Juli 2024. Model Naive digunakan sebagai model dasar (baseline) tolok ukur peramalan deret waktu murni, XGBoost diterapkan untuk menangkap interaksi non-linear antarfaktor cuaca, dan LSTM digunakan untuk memodelkan pola ketergantungan waktu jangka panjang.

Evaluasi performa dilakukan menggunakan metrik Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), dan koefisien determinasi (R²). Pembagian data latih dan data uji dilakukan secara kronologis untuk mencegah kebocoran data (data leakage). Hasil prediksi ini diharapkan dapat menjadi rujukan sistem kewaspadaan dini bagi dinas kesehatan, serta mendukung pencapaian SDG 3 Target 3.3 dalam menanggulangi penyakit menular.

### 1.2 Rumusan Masalah

1. Bagaimana merancang, melatih, dan mengevaluasi tiga model prediksi (Naive Baseline, XGBoost, dan LSTM) pada data deret waktu kasus DBD DKI Jakarta periode 2010 sampai 2024?
2. Model manakah di antara Naive Baseline, XGBoost, dan LSTM yang memberikan performa terbaik berdasarkan metrik MAE, RMSE, dan R² pada data uji kronologis?

### 1.3 Tujuan Penelitian

1. Mengolah dan menyelaraskan dataset kasus DBD bulanan dengan parameter cuaca BMKG di DKI Jakarta periode Januari 2010 sampai Juli 2024 serta membentuk fitur jeda waktu (time lag).
2. Membangun dan menguji model Naive Baseline, XGBoost, dan LSTM dengan skema pembagian data secara kronologis.
3. Menganalisis pengaruh fitur jeda waktu terhadap peningkatan akurasi estimasi pada ketiga model yang diuji.
4. Membandingkan performa ketiga model menggunakan metrik MAE, RMSE, dan R² untuk menentukan model dengan kesalahan prediksi terendah.
5. Menyusun simpulan hasil pemodelan sebagai bahan pendukung kewaspadaan dini penyebaran DBD yang selaras dengan SDG 3 Target 3.3.

### 1.4 Keterkaitan dengan SDGs dan Pertimbangan Etika

Rincian keterkaitan penelitian ini dengan Sustainable Development Goals (SDG 3 Target 3.3) serta aspek etika pengolahan data disajikan pada Tabel 1.1:

#### Tabel 1.1: Keterkaitan dengan SDGs dan Pertimbangan Etika

| Komponen Evaluasi | Deskripsi Keterkaitan dan Implementasi |
| :--- | :--- |
| **SDG yang Dipilih** | SDG 3: Kehidupan Sehat dan Sejahtera (Good Health and Well-being). |
| **Target SDG Relevan** | Target 3.3: Mengakhiri epidemi AIDS, tuberkulosis, malaria, dan penyakit tropis terabaikan (NTDs) serta penyakit menular lainnya. |
| **Masalah Nyata** | Tingginya potensi penyebaran DBD di permukiman padat Provinsi DKI Jakarta serta perlunya perkiraan awal lonjakan kasus berbasis cuaca untuk mendukung kesiapsiagaan dinas kesehatan. |
| **Peran Machine Learning** | Machine learning dan deep learning digunakan untuk menemukan pola non-linear dan ketergantungan waktu antara perubahan cuaca dan siklus hidup nyamuk, guna memproyeksikan kasus pada periode berikutnya. |
| **Indikator Kontribusi** | Tersedianya perbandingan performa model yang terukur (MAE, RMSE, R²) sebagai acuan teknis pengembangan sistem deteksi dini (early warning system). Kontribusi proyek ini bersifat tidak langsung terhadap mitigasi penyakit. |
| **Pertimbangan Etika** | Dataset hanya menggunakan data agregat statistik per wilayah tanpa identitas pasien (bebas PII). Model ini dirancang sebagai alat bantu perencanaan dinas kesehatan, bukan sebagai penentu diagnosis medis individu. |
| **Sumber Ide** | Kekhawatiran terhadap siklus tahunan kenaikan kasus DBD di DKI Jakarta dan ketersediaan data terbuka cuaca BMKG serta data surveilans Dinkes DKI. |

---

## BAB II. LANDASAN KERANGKA KERJA DAN FORMULASI DATASET

### 2.1 Alur Kerangka Kerja ML Lifecycle (L-M-O-P)

Pelaksanaan proyek ini mengikuti empat tahap Machine Learning Lifecycle: tahap Learning Problem (L) berfokus pada perumusan tugas regresi tabular berbasis cuaca harian untuk memprediksi total kasus DBD bulanan **2 bulan ke depan** (*lead time* `+2 bulan`) dan pemeriksaan dataset; tahap Model Design (M) menentukan formulasi tiga model (Naive Baseline, XGBoost, dan LSTM); tahap Optimization (O) mencakup pembersihan data hilang, rekayasa fitur jendela cuaca 7–60 hari, penyetelan hyperparameter, dan fungsi loss MSE; serta tahap Predict and Evaluate (P) menguji prediksi pada data uji kronologis berbasis MAE, RMSE, dan R².

### 2.2 Formulasi Learning Problem dan Spesifikasi Dataset

Rumusan teknis masalah pembelajaran mesin dan spesifikasi dataset dirangkum pada Tabel 2.1:

#### Tabel 2.1: Formulasi Learning Problem dan Spesifikasi Dataset

| Komponen Masalah | Formulasi Formal dan Spesifikasi Teknis |
| :--- | :--- |
| **Target Prediksi** | Jumlah kasus DBD bulanan pada **2 bulan ke depan** (`target_dengue_m2` pada `ym + 2 bulan`) di Provinsi DKI Jakarta berdasarkan kondisi cuaca harian terkini (`ym`). Jenis tugas adalah *Supervised Regression* berbasis *lead time* tetap (bukan peramalan *time-series* multi-tahun). |
| **Objective Matematis** | Meminimalkan fungsi loss Mean Squared Error (MSE) selama proses pelatihan model. Evaluasi akhir dihitung menggunakan metrik MAE, RMSE, dan R² pada data uji kronologis. |
| **Karakteristik Dataset** | Data sekunder integrasi surveilans kasus DBD bulanan OpenDengue DKI Jakarta dan data cuaca harian BMKG (Stasiun Kemayoran 96745 dan Tanjung Priok 96741 dari Kaggle Climate Data Daily IDN 2010-2020 serta Jakarta Dengue & Weather 2021-2024) pada resolusi **harian** dari 1 Januari 2010 sampai 31 Mei 2024 (**5.265 baris harian x 18 kolom**, dengan target kasus DBD 2 bulan ke depan `2010-03` s.d. `2024-07`). Variabel input cuaca harian mencakup Suhu (`Tn`, `Tx`, `Tavg`), Kelembapan (`RH_avg`), Curah Hujan (`RR`), Penyinaran Matahari (`ss`), dan Kecepatan Angin (`ff_x`, `ff_avg`) beserta ringkasan jendela 7–60 hari terakhir. |
| **Skema Partisi Data** | Data dibagi menjadi data latih (Train 70,2% / 120 bln), validasi (Validation 15,2% / 26 bln), dan uji (Test 14,6% / 25 bln) secara **kronologis berbasis blok bulan** tanpa pengacakan (*no shuffle*) agar hari-hari dalam bulan yang sama tidak terpecah dan tidak terjadi kebocoran data (*data leakage*). |

---

## BAB III. RENCANA PENDEKATAN PEMODELAN DAN EVALUASI

### 3.1 Model Baseline: Naive Forecaster (Persistence Model)

Model acuan dasar (baseline) yang digunakan adalah Naive Forecaster (Persistence Model). Pada skenario prediksi **2 bulan ke depan** dari hari observasi di bulan berjalan ($m$), laporan resmi kasus DBD bulan berjalan belum terbit sehingga angka kasus terakhir yang diketahui adalah realisasi bulan sebelumnya ($m-1$, yaitu `dengue_prev_known`). Model ini menetapkan aturan deterministik tanpa optimasi bobot bahwa perkiraan kasus DBD 2 bulan ke depan diasumsikan sama dengan kasus bulan terakhir yang diketahui:
$$\hat{y}_{m+2} = y_{m-1}$$
Hasil pengujian model dasar Naive ini menjadi tolok ukur batas bawah ilmiah (*lower-bound benchmark*): model **XGBoost** dan **LSTM** berbasis cuaca harus mampu mengungguli galat prediksi tebakan Naive sederhana ini.

### 3.2 Model Advanced Machine Learning: XGBoost Regressor

Model machine learning lanjutan yang digunakan adalah XGBoost (Extreme Gradient Boosting) Regressor. XGBoost merupakan algoritma *ensemble* berbasis pohon keputusan berulang (*gradient boosted decision trees*) yang efektif untuk data tabular multivariat. Model ini dilatih menggunakan **38 fitur meteorologi murni** (8 parameter cuaca harian + ringkasan jendela 7, 14, 30, dan 60 hari terakhir + encoding siklikal bulan, tanpa input histori kasus DBD) untuk memodelkan hubungan non-linear dan interaksi antarfaktor cuaca terhadap lonjakan kasus DBD 2 bulan ke depan.

### 3.3 Model Deep Learning: Long Short-Term Memory (LSTM)

Model deep learning yang diterapkan adalah arsitektur Long Short-Term Memory (LSTM). Pada desain berbasis data harian ini, LSTM tidak dipakai untuk peramalan berantai multi-tahun, melainkan menerima jendela geser (*sliding window*) **30–60 hari cuaca harian terakhir** (`[samples, timesteps, features]`) guna mempelajari pola sekuensial kelembapan, curah hujan, dan suhu yang memicu perkembangbiakan nyamuk *Aedes aegypti* 2 bulan ke depan.

### 3.4 Desain Eksperimen dan Metrik Pengujian

Semua model diuji menggunakan protokol eksperimen yang seragam pada partisi data kronologis berbasis blok bulan yang sama tanpa pengacakan data. Evaluasi kuantitatif menggunakan tiga metrik utama: Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), dan koefisien determinasi (R²).

---

## BAB IV. DATA UNDERSTANDING

### 4.1 Informasi Dataset

**Sumber Dataset:**
1. **Indonesia Climate Daily (BMKG 2010-2020):** [kaggle.com/datasets/greegtitan/indonesia-climate](https://www.kaggle.com/datasets/greegtitan/indonesia-climate) (`589.265` baris x `12` kolom, `34,1839 MB`, CSV)
2. **Jakarta Dengue & Weather (BMKG 2021-2024):** [kaggle.com/datasets/yutakatarokusumah/jakarta-dengue-weather-2021-2024](https://www.kaggle.com/datasets/yutakatarokusumah/jakarta-dengue-weather-2021-2024) (`2.922` baris x `14` kolom, `0,1956 MB`, CSV)
3. **OpenDengue DKI Jakarta (2004-2024):** [opendengue.org/data.html](https://opendengue.org/data.html) V1.3.1 (`232` baris x `9` kolom setelah filter wilayah DKI Jakarta bulanan, `0,0166 MB`, CSV)

**Deskripsi Dataset Terintegrasi Final (`data/merged/dki_jakarta_dengue_weather_2010_2024_daily.csv`):**
- **Metode Integrasi:** Catatan meteorologi harian BMKG dari dua stasiun referensi DKI Jakarta (**Stasiun Kemayoran `96745`** dan **Stasiun Tanjung Priok `96741`**) pada periode **1 Januari 2010 s.d. 31 Mei 2024** dibersihkan dari kode sentinel (`>= 8888` dan nilai negatif), dirata-ratakan ke tingkat harian DKI Jakarta, lalu dipasangkan dengan target total kasus DBD bulanan OpenDengue **2 bulan ke depan (`ym + 2`, yaitu `2010-03` s.d. `2024-07`)** melalui skrip [`src/build_dataset.py`](src/build_dataset.py).
- **Jumlah baris (rows):** `5.265` hari kalender berurutan (`2010-01-01` s.d. `2024-05-31`)
- **Jumlah kolom (columns/features):** `18`
- **Tipe data:** Tabular Harian Multivariat (*Daily Weather → Monthly Target +2 Bulan*)
- **Ukuran dataset:** `0,6453 MB` (`660,75 KB`)
- **Format file:** `CSV`

### 4.2 Deskripsi Fitur

| Nama Fitur | Tipe Data | Deskripsi | Contoh Nilai |
| :--- | :--- | :--- | :--- |
| `date` | String (`str`) | Tanggal observasi cuaca harian (`YYYY-MM-DD`) | `2010-01-01`, `2010-01-02`, `2010-01-03` |
| `ym` | String (`str`) | Periode tahun-bulan observasi cuaca (`YYYY-MM`) | `2010-01`, `2010-02` |
| `year` | Integer (`int32`) | Tahun observasi (`2010` s.d. `2024`) | `2010`, `2011`, `2012` |
| `month` | Integer (`int32`) | Bulan kalender observasi (`1` s.d. `12`) | `1`, `2`, `3` |
| `day` | Integer (`int32`) | Tanggal dalam bulan (`1` s.d. `31`) | `1`, `2`, `3` |
| `day_of_year` | Integer (`int32`) | Hari ke-*n* dalam tahun (`1` s.d. `366`) | `1`, `2`, `3` |
| `Tn` | Float (`float64`) | Rata-rata suhu udara minimum harian antar stasiun BMKG (°C) | `26.0`, `25.5` |
| `Tx` | Float (`float64`) | Rata-rata suhu udara maksimum harian antar stasiun BMKG (°C) | `32.3`, `33.4` |
| `Tavg` | Float (`float64`) | Rata-rata suhu udara harian antar stasiun BMKG (°C) | `28.75`, `28.50`, `28.95` |
| `RH_avg` | Float (`float64`) | Rata-rata kelembapan udara relatif harian antar stasiun (%) | `75.0`, `72.0`, `73.0` |
| `RR` | Float (`float64`) | Rata-rata curah hujan harian antar stasiun BMKG (mm/hari) | `0.00`, `12.85`, `0.25` |
| `ss` | Float (`float64`) | Rata-rata durasi penyinaran matahari harian (jam/hari) | `3.15`, `5.70`, `2.85` |
| `ff_x` | Float (`float64`) | Rata-rata kecepatan angin maksimum harian antar stasiun (m/s) | `4.5`, `5.0`, `6.0` |
| `ff_avg` | Float (`float64`) | Rata-rata kecepatan angin harian antar stasiun (m/s) | `4.0`, `2.5`, `3.5` |
| `dengue_current_month` | Float (`float64`) | Konteks EDA: total kasus DBD OpenDengue pada bulan `ym` (tidak dipakai sebagai input) | `1486.0` |
| `dengue_prev_known` | Float (`float64`) | Khusus *Naive Baseline*: total kasus DBD bulan `ym-1` yang sudah terbit sebelum hari $t$ | `807.0` |
| `target_ym` | String (`str`) | Periode bulan target 2 bulan ke depan (`ym + 2`, `2010-03` s.d. `2024-07`) | `2010-03` |
| `target_dengue_m2` | Float (`float64`) | **Target (`y`):** Total kasus DBD DKI Jakarta pada `target_ym` (+2 bulan) | `2570.0` |

### 4.3 Kondisi Data

- **Missing Values:** Pada level harian BMKG, curah hujan `RR` memiliki `264` baris kosong (`5,01%`), sedangkan 7 parameter cuaca lainnya hanya memiliki `13–22` baris kosong (`0,25%–0,42%`). Pada target `target_dengue_m2`, terdapat `90` baris kosong (`1,71%`) yang berasal dari **3 bulan terisolasi** OpenDengue (`2011-04`, `2016-02`, `2020-09`).
- **Duplicate Data:** **0 baris duplikat** dan **0 duplikat tanggal**; seluruh `5.265` hari kalender hadir berurutan.
- **Outliers:** Pemeriksaan metode IQR mendeteksi nilai ekstrem atas pada curah hujan harian `RR` (`734` hari / `14,68%`, hingga `262,25 mm`) dan target KLB `target_dengue_m2` (`241` baris / `4,66%`, puncak `3.781` kasus pada `2016-04` dan `3.164` kasus pada `2024-04`). Seluruh nilai ini valid secara meteorologis/epidemiologis sehingga **tidak dihapus**.
- **Imbalanced Data:** Tugas penelitian berupa **regresi kontinu** (bukan klasifikasi), sehingga ketidakseimbangan kelas tidak berlaku. Distribusi target `target_dengue_m2` miring ke kanan (*right-skewed*, skewness = `2,022`, median = `482,0`, mean = `684,11`).
- **Noise & Data Quality Issues:** Kode sensor error BMKG (`>= 8888`) serta nilai negatif telah dibersihkan sebelum integrasi (`0` nilai sentinel/negatif tersisa).
- **Asumsi Data:** Karena seluruh hari dalam satu bulan `ym` berbagi nilai `target_dengue_m2` yang identik, pemisahan Train/Validation/Test **wajib dilakukan berdasarkan blok bulan kronologis** (tanpa *random split* per hari) untuk mencegah kebocoran target antarpartisi.

### 4.4 Exploratory Data Analysis (EDA)

Detail kode dan output eksplorasi tersedia pada [`notebooks/01_learning_problem_eda.ipynb`](notebooks/01_learning_problem_eda.ipynb).

#### Visualisasi 1: Tren Bulanan Kasus DBD DKI Jakarta (2010-2024)

![Tren Bulanan Kasus DBD](reports/figures/fig_01_dengue_timeseries.png)

**Insight:** Deret waktu kasus DBD DKI Jakarta memperlihatkan pola musiman berulang setiap tahun disertai lonjakan epidemi besar pada **April 2016 (`3.781` kasus)** dan **April 2024 (`3.164` kasus)**, serta penurunan tajam selama PSBB/PPKM COVID-19 (`2020–2021`).

#### Visualisasi 2: Profil Musiman Curah Hujan dan Kelembapan terhadap Kasus DBD

![Profil Musiman Bulanan](reports/figures/fig_02_seasonality_profile.png)

**Insight:** Secara rata-rata historis 2010-2024, puncak curah hujan (`522,10 mm`) terjadi pada **Februari**, sedangkan puncak rata-rata kasus DBD muncul **2 bulan setelahnya** pada **April (`1.330,43` kasus)**, memvalidasi perumusan target `+2 bulan ke depan`.

#### Visualisasi 3: Distribusi Nilai Variabel Cuaca Harian dan Target

![Distribusi Fitur Utama](reports/figures/fig_03_distributions.png)

**Insight:** Curah hujan harian (`RR`) berdistribusi sangat miring ke kanan (*zero-inflated* diselingi hujan ekstrem), begitu pula target `target_dengue_m2`. Sebaliknya, `Tavg` dan `RH_avg` lebih simetris. Perbedaan rentang skala antarfitur menegaskan perlunya standardisasi (`StandardScaler`).

#### Visualisasi 4: Heatmap Korelasi Cuaca Harian & Rolling (30–60 Hari) terhadap Target (+0 s.d. +3 Bulan)

![Heatmap Korelasi Lag](reports/figures/fig_04_lag_correlation_heatmap.png)

**Insight:** Cuaca 1 hari tunggal masih berisik (`RR` 1 hari hanya `0,177` pada `+2 bln`, `RH_avg` `0,362`), sedangkan ringkasan **rolling 30 hari** melonjak menjadi `RH_avg (Roll 30h) = 0,475`, `Hari Hujan (Roll 30h) = 0,458`, `RR_sum (Roll 30h) = 0,422`, dan `ss (Roll 30h) = -0,394`. Pada horizon **`+2 bulan`**, korelasi kasus DBD terakhir yang diketahui (`DBD Terakhir ym-1`) turun menjadi **`0,322`** — lebih lemah dibanding fitur cuaca!

---

## BAB V. DATA PREPARATION

Detail kode preprocessing dan verifikasi anti-leakage tersedia pada [`notebooks/02_data_preparation.ipynb`](notebooks/02_data_preparation.ipynb).

### 5.1 Data Cleaning

- **Cuaca Harian (`8` parameter):** Kekosongan harian BMKG (`0,25%–5,01%`) ditangani dengan *forward-fill* kausal (`ffill`, ditambah `bfill` tepi partisi bila perlu) secara **terisolasi di dalam masing-masing partisi** sehingga tidak terjadi kebocoran nilai hari esok maupun antarpartisi.
- **Target Bulanan (`target_dengue_m2`):** Ketiga bulan kosong OpenDengue (`2011-04 = 651,0`, `2016-02 = 2.034,5` pada Train; `2020-09 = 55,5` pada Validation; `0` missing pada Test) diinterpolasi secara linear per partisi di tingkat bulan, lalu dipetakan kembali ke baris harian bulan pasangannya (`2011-02`, `2015-12`, `2020-07`).
- **Outliers:** Dipertahankan seluruhnya karena hujan ekstrem dan lonjakan KLB (`3.781` dan `3.164` kasus) merupakan kejadian nyata yang wajib dipelajari model.

![Verifikasi Interpolasi Cleaning](reports/figures/fig_05_cleaning_interpolation.png)

### 5.2 Feature Engineering

Seluruh **38 fitur prediktor** dibentuk murni dari kondisi cuaca harian hingga hari $t$ dan kalender siklikal, **tanpa menyertakan histori kasus DBD (`dengue_lag`)**:
1. **Cuaca Harian Hari-$t$ (`8` fitur):** `Tn`, `Tx`, `Tavg`, `RH_avg`, `RR`, `ss`, `ff_x`, `ff_avg`.
2. **Jendela 7 Hari (`6` fitur):** `Tavg_roll7_mean`, `RH_avg_roll7_mean`, `RR_roll7_sum`, `rain_days_roll7`, `ss_roll7_mean`, `ff_avg_roll7_mean`.
3. **Jendela 14 Hari (`6` fitur):** `Tavg_roll14_mean`, `RH_avg_roll14_mean`, `RR_roll14_sum`, `rain_days_roll14`, `ss_roll14_mean`, `ff_avg_roll14_mean`.
4. **Jendela 30 Hari (`8` fitur):** `Tn_roll30_mean`, `Tx_roll30_mean`, `Tavg_roll30_mean`, `RH_avg_roll30_mean`, `RR_roll30_sum`, `rain_days_roll30`, `ss_roll30_mean`, `ff_avg_roll30_mean`.
5. **Jendela 60 Hari (`8` fitur):** `Tn_roll60_mean`, `Tx_roll60_mean`, `Tavg_roll60_mean`, `RH_avg_roll60_mean`, `RR_roll60_sum`, `rain_days_roll60`, `ss_roll60_mean`, `ff_avg_roll60_mean`.
6. **Siklikal Bulan (`2` fitur):** `month_sin` dan `month_cos`.

Dua bulan pertama (`2010-01` s.d. `2010-02`) berperan sebagai *warm-up* jendela 60 hari sehingga menghasilkan **5.206 sampel harian efektif (`171` bulan lengkap: `2010-03-01` s.d. `2024-05-31`)** dengan `0` missing value. Kolom `dengue_prev_known` disimpan terpisah hanya untuk *Naive Baseline*.

### 5.3 Data Transformation

- **Cyclical Encoding (`month_sin`, `month_cos`):** Menjaga kontinuitas jarak bulan Desember (`12`) dan Januari (`1`) pada lingkaran satuan `[-1, 1]`.
- **Standardization (`StandardScaler`):** Menyetarakan skala seluruh 38 fitur numerik (`RR_roll60_sum` `0–1.898,95 mm` vs `ff_avg` `0–6,50 m/s` dan `month_sin` `[-1, 1]`). Proses `.fit()` dilakukan **eksklusif pada `X_train`** setelah proses *splitting*.

### 5.4 Data Splitting

**Strategi pembagian data (Chronological Month-Block Split 70:15:15, tanpa *shuffle*, `RANDOM_STATE=42`):**

| Partisi | Proporsi | Jumlah Hari | Jumlah Bulan | Rentang Tanggal Input | Rentang Target (+2 bln) | Mean Target | Max Target |
| :--- | :---: | :---: | :---: | :--- | :--- | :---: | :---: |
| **Training Set** | 70,2% | **3.653** | 120 | `2010-03-01` s.d. `2020-02-29` | `2010-05` s.d. `2020-04` | `718,62` | `3.781,0` |
| **Validation Set** | 15,2% | **791** | 26 | `2020-03-01` s.d. `2022-04-30` | `2020-05` s.d. `2022-06` | `362,84` | `1.055,0` |
| **Test Set (Locked)** | 14,6% | **762** | 25 | `2022-05-01` s.d. `2024-05-31` | `2022-07` s.d. `2024-07` | `739,38` | `3.164,0` |

![Pembagian Dataset Kronologis](reports/figures/fig_06_chronological_split.png)

- **Alasan Pemilihan Strategi:** Memisahkan blok bulan secara kronologis menjamin tidak ada hari dalam bulan input (`ym`) maupun bulan target (`target_ym`) yang tumpang-tindih antarpartisi (*0% target leakage*), sementara KLB 2024 (`3.164` kasus) tetap berada di Test Set untuk menguji generalisasi akhir.
- **Verifikasi Anti-Leakage:** `StandardScaler` di-*fit* hanya pada `X_train` (`mean ≈ -0,000000`, `std = 1,0000`), sedangkan `X_val_scaled` (`mean = 0,1476`) dan `X_test_scaled` (`mean = 0,1097`) hanya mengalami `.transform()`. **Test set dikunci hingga evaluasi akhir (Tahap `[P]`).**

---

## BAB VI. MODELING

Detail perancangan dan evaluasi model Machine Learning pada data validasi.

### 6.1 Model 1 — Baseline Model

Detail kode eksekusi dan analisis residual tersedia pada [`notebooks/03_model_design_baseline_ml.ipynb`](notebooks/03_model_design_baseline_ml.ipynb).

#### 6.1.1 Deskripsi Model
- **Nama Model:** Naive Persistence Forecaster (*Last-Known Monthly Persistence Baseline*)
- **Teori Singkat:** Beroperasi secara deterministik murni tanpa optimasi parameter bobot dengan aturan $\hat{y}_{m+2} = y_{m-1}$ (mengasumsikan jumlah kasus DBD 2 bulan ke depan sama dengan angka kasus bulan terakhir yang sudah terbit sebelum hari observasi, `dengue_prev_known`).
- **Alasan Pemilihan:** Tolok ukur batas bawah (*lower-bound benchmark*) tanpa memakai fitur cuaca. Pada horizon `+2 bulan`, korelasi `dengue_prev_known` (`0,322`) lebih lemah daripada fitur cuaca, sehingga memberi pembanding yang jelas bagi **XGBoost** dan **LSTM**.

#### 6.1.2 Hypothesis Space & Inductive Bias
- **Model Family / Arsitektur:** *Non-parametric persistence heuristic* (model deterministik tanpa parameter bobot bebas).
- **Hypothesis Space ($\mathcal{H}$):** $\mathcal{H} = \lbrace f(x_t) = y_{m-1} \rbrace$ (*singleton*, dimensi VC = 0, memetakan kolom `dengue_prev_known`). Model sepenuhnya mengabaikan seluruh **38 fitur cuaca harian, *rolling* cuaca 7–60 hari, dan kalender**.
- **Inductive Bias / Asumsi:** Mengasumsikan tingkat kasus DBD statis selama 3 bulan antara bulan laporan terakhir ($m-1$) dan bulan target ($m+2$).
- **Implikasi terhadap Data:** Mengalami **keterlambatan fase 3 bulan** saat perubahan musim dan lonjakan kasus, sehingga menjadi justifikasi perlunya model multivariat berbasis cuaca (**XGBoost** & **LSTM**).

#### 6.1.3 Implementasi Ringkas
Model dibungkus dalam *class* standar scikit-learn `NaivePersistenceRegressor` (`lag_column="dengue_prev_known"`) dan disimpan ke `models/baseline_model.pkl` via `joblib`.

#### 6.1.4 Optimization: Objective, Hyperparameter & Regularisasi
- **Objective:** Evaluasi diukur pada `target_dengue_m2` menggunakan metrik regresi standar: MAE, RMSE, R², dan MAPE.
- **Hyperparameter:** `0` / *None* (aturan deterministik tetap tanpa penyetelan).
- **Regularisasi:** Tidak diperlukan ($d_{VC} = 0$, risiko *overfitting* nol).

#### 6.1.5 Hasil Awal Validasi Model Baseline
Evaluasi dilakukan secara ketat pada **Validation Set (`791` baris harian / `26` bulan target `2020-05` s.d. `2022-06`)**; data uji (*Test Set*) tetap dikunci rapat:

| Metrik Evaluasi | Skor Validasi | Definisi & Interpretasi |
| :--- | :---: | :--- |
| **MAE (Mean Absolute Error)** | **244,91 kasus** | Rata-rata galat absolut prediksi +2 bulan dari kasus terakhir yang diketahui |
| **RMSE (Root Mean Squared Error)** | **357,55 kasus** | Akar rata-rata kuadrat galat (penalti lebih berat pada deviasi besar) |
| **R² (Koefisien Determinasi)** | **-0,4102** | Lebih buruk dari tebakan rata-rata karena keterlambatan fase 3 bulan |
| **MAPE (Mean Absolute Percentage Error)** | **132,48%** | Rata-rata persentase kesalahan relatif terhadap kasus aktual target |

![Evaluasi Baseline dan Analisis Residual](reports/figures/fig_07_baseline_val_prediction_residual.png)

**Temuan Kunci:**
1. Nilai **$R^2 = -0,4102$** dan **MAE = `244,91` kasus** menunjukkan bahwa menyalin angka kasus bulan terakhir yang diketahui tidak memadai untuk prediksi **+2 bulan ke depan**.
2. Analisis residual memperlihatkan keterlambatan fase 3 bulan yang ekstrem: *overestimation* hingga **`-960,0` kasus** pada target `2020-06` (aktual `350,0` vs prediksi `1.310,0`) saat kasus turun akibat PSBB COVID-19, dan *underestimation* hingga **`+600,0` kasus** pada target `2022-05` (aktual `1.055,0` vs prediksi `455,0`) saat kasus melonjak.
3. Kesenjangan besar ini memberi landasan empiris yang kuat bagi **Model 2 (XGBoost Regressor)** dan **Model 3 (LSTM)** untuk memanfaatkan **38 fitur cuaca harian & *rolling* 7–60 hari** guna mengantisipasi lonjakan DBD 2 bulan lebih awal.

### 6.2 Model 2 — ML / Advanced Model

> [!NOTE]
> **Status Sinkronisasi Revisi Harian:** Dokumentasi & hasil pada sub-bab `6.2` di bawah ini masih berasal dari eksekusi skema bulanan sebelumnya (`121/26/26`, `29` fitur) dan menunggu eksekusi ulang [`notebooks/03_model_design_advanced_ml.ipynb`](notebooks/03_model_design_advanced_ml.ipynb) pada dataset harian baru (`3.653 / 791 / 762` baris, `38` fitur cuaca, target `target_dengue_m2`).

Detail perancangan, implementasi, *hyperparameter tuning*, dan evaluasi model Machine Learning lanjutan tersedia pada [`notebooks/03_model_design_advanced_ml.ipynb`](notebooks/03_model_design_advanced_ml.ipynb).

#### 6.2.1 Deskripsi Model [M]
- **Nama Model:** XGBoost Regressor (`xgboost.XGBRegressor`)
- **Teori Singkat:** XGBoost (Extreme Gradient Boosting) adalah algoritma *ensemble* berbasis pohon keputusan berulang (*gradient boosted decision trees*). Algoritma ini meminimalkan fungsi *loss* (Mean Squared Error) secara aditif pada setiap iterasi menggunakan pendekatan ekspansi deret Taylor orde kedua (gradien orde pertama $g_i$ dan hessian orde kedua $h_i$). Setiap pohon baru dilatih untuk memprediksi residual galat dari gabungan pohon sebelumnya:
  $$\hat{y}_i^{(t)} = \hat{y}_i^{(t-1)} + f_t(x_i)$$
- **Alasan Pemilihan:** Karakteristik data peramalan DBD bulanan bersifat non-linear dengan interaksi multivariat yang kompleks antarfaktor cuaca (curah hujan, hari hujan, suhu, dan kelembapan) pada jeda waktu biologis (*lag 1* dan *lag 2*). XGBoost sangat unggul dalam memodelkan interaksi non-linear tanpa memerlukan asumsi normalitas distribusi, memiliki efisiensi komputasi tinggi, serta mengintegrasikan regularisasi matematis untuk mencegah *overfitting*.
- **Keunggulan:**
  1. Mampu menangkap interaksi fitur non-linear orde tinggi antarfaktor meteorologi secara otomatis.
  2. Dilengkapi fungsi regularisasi L1 (*Lasso / reg_alpha*) dan L2 (*Ridge / reg_lambda*) bawaan untuk mengontrol kompleksitas bobot daun.
  3. Memiliki kemampuan memberikan estimasi kepentingan fitur (*Feature Importance / Gain*) secara transparan untuk interpretabilitas epidemiologis.
- **Kelemahan:**
  1. Secara inheren memperlakukan baris data sebagai tabular independen, sehingga struktur ketergantungan waktu harus direkayasa secara eksplisit melalui fitur *lag* dan *rolling window*.
  2. Rentan mengalami *overfitting* apabila kedalaman pohon (*max_depth*) tidak dibatasi pada dataset berukuran kecil ($N=121$ baris latih).
  3. Tidak dapat mengekstrapolasi nilai target di luar rentang nilai ekstrem historis yang pernah teramati pada data latih.

#### 6.2.2 Hypothesis Space & Inductive Bias [M]
- **Model Family / Arsitektur:** Ansambel Pohon Keputusan Berulang (*Gradient Boosted Regression Trees*).
- **Hypothesis Space ($\mathcal{H}$):** Himpunan fungsi aditif konstan bertingkat (*piecewise constant functions*) yang dibentuk dari penjumlahan sejumlah $K$ pohon regresi:
  $$\mathcal{H} = \left\lbrace f(x) = \sum_{k=1}^K f_k(x) \;\middle|\; f_k \in \mathcal{F} \right\rbrace$$
  Ruang hipotesis ini sangat ekspresif karena mempartisi ruang fitur 29 dimensi secara ortogonal menjadi daerah-daerah hiper-persegi dan memodelkan interaksi non-linear antarfaktor cuaca.
- **Inductive Bias / Asumsi:**
  1. Target kontinu dapat didekati secara optimal melalui kombinasi linear dari pemisahan ambang batas (*threshold splits*) ortogonal.
  2. Koreksi residual berurutan (*boosting*) dengan tingkat pembelajaran kecil (*shrinkage / learning rate*) menghasilkan generalisasi yang lebih baik daripada menumbuhkan satu pohon besar.
  3. Struktur pohon yang lebih dangkal (*shallow trees*) dengan bobot daun yang tereduksi oleh penalti L1/L2 lebih disukai (prinsip *Occam's Razor*).
- **Perbandingan dengan Baseline:**
  Baseline Naive Forecaster hanya mengasumsikan $\hat{y}_t = y_{t-1}$ tanpa parameter bebas dan mengabaikan seluruh variabel meteorologi. Sebaliknya, XGBoost secara aktif mengekstrak interaksi non-linear dari 29 fitur historis (seperti pengaruh gabungan kelembapan tinggi dan curah hujan pada lag 2 bulan), sehingga mampu mendeteksi potensi penyimpangan kasus dari tren bulan sebelumnya.

#### 6.2.3 Implementasi Ringkas [M]
Model diinisialisasi dan dilatih menggunakan interface scikit-learn dari `xgboost`:
```python
import xgboost as xgb

model_advanced = xgb.XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    subsample=1.0,
    colsample_bytree=1.0,
    reg_alpha=0.0,
    reg_lambda=1.0,
    random_state=42,
    objective="reg:squarederror",
    n_jobs=-1,
)
model_advanced.fit(X_train, y_train)
y_pred_advanced = model_advanced.predict(X_val)
```

#### 6.2.4 Optimization: Hyperparameter Tuning [O]
- **Parameter Awal (Default):** `n_estimators=100`, `max_depth=6`, `learning_rate=0.1`, `reg_alpha=0.0`, `reg_lambda=1.0`.
- **Metode Tuning:** Pencarian Grid Sistematis (*Grid Search*) pada ruang parameter relevan dengan skema evaluasi performa kuadratik (RMSE) langsung pada *Validation Set* kronologis (26 sampel, April 2020 s.d. Mei 2022).
- **Search Space:**
  - `n_estimators`: `[30, 50, 100]`
  - `max_depth`: `[3, 4, 6]`
  - `learning_rate`: `[0.05, 0.1]`
  - `subsample`: `[0.8, 1.0]`
  - `colsample_bytree`: `[0.8, 1.0]`
  - `reg_alpha` (L1): `[0.0, 1.0, 5.0]`
  - `reg_lambda` (L2): `[1.0, 5.0]`
- **Best Parameters Terpilih:**
  - `max_depth`: `4`
  - `n_estimators`: `30`
  - `learning_rate`: `0.1`
  - `subsample`: `1.0`
  - `colsample_bytree`: `0.8`
  - `reg_alpha`: `5.0`
  - `reg_lambda`: `1.0`
- **Perbandingan Skor Validasi Sebelum vs Sesudah Tuning:**

| Parameter / Metrik | XGBoost Awal (Default) | XGBoost Terbaik (Tuned) | Perubahan / Efisiensi |
| :--- | :---: | :---: | :--- |
| **Konfigurasi Utama** | depth=6, n=100, reg_a=0.0 | depth=4, n=30, reg_a=5.0, col=0.8 | Model lebih ringkas & teratur |
| **MAE (Mean Absolute Error)** | **198,64 kasus** | **191,09 kasus** | Error berkurang `7,55` kasus |
| **RMSE (Root Mean Squared Error)** | **282,11 kasus** | **248,11 kasus** | Error kuadratik turun **12,1%** |
| **R² (Koefisien Determinasi)** | **0,1887** | **0,3725** | Daya eksplanasi melonjak **+0,1838** |

#### 6.2.5 Kontrol Overfitting [O]
Mengingat data latih hanya terdiri dari 121 sampel bulanan, risiko *overfitting* ditangani secara ketat melalui:
1. **Pembatasan Kedalaman Pohon (`max_depth=4`):** Mengurangi kapasitas pohon agar tidak membentuk percabangan yang menghafal fluktuasi noise acak data latih.
2. **Pengurangan Jumlah Estimator (`n_estimators=30`):** Menghentikan penambahan pohon sebelum ansambel mempelajari residual yang tidak relevan.
3. **Subsampling Kolom Fitur (`colsample_bytree=0.8`):** Memilih 80% fitur secara acak pada setiap pembuatan pohon untuk mendiversifikasi ansambel dan mereduksi korelasi antar-pohon.
4. **Regularisasi L1 Kuat (`reg_alpha=5.0`):** Mendorong bobot daun yang *sparse*, secara efektif mematikan kontribusi fitur cuaca yang memiliki korelasi semu.

#### 6.2.6 Hasil Evaluasi Model Advanced pada Validation Set [O → P]
Evaluasi dilakukan secara eksklusif pada **Validation Set (26 sampel, April 2020 s.d. Mei 2022)** dengan **Test Set tetap terkunci**:

![Prediksi XGBoost vs Aktual](reports/figures/fig_08_xgboost_val_predictions.png)

![Analisis Feature Importance XGBoost](reports/figures/fig_09_xgboost_feature_importance.png)

![Analisis Residual Error XGBoost](reports/figures/fig_10_xgboost_residual_analysis.png)

**Temuan Kunci Pemodelan Advanced:**
1. **Peningkatan Substansial Pasca Tuning:** Penyetelan hyperparameter berhasil memangkas RMSE dari `282,11` menjadi `248,11` dan melipatgandakan $R^2$ dari `0,1887` menjadi `0,3725`.
2. **Validasi Peran Faktor Meteorologi (*Feature Importance*):** Selain inersia target masa lalu (`dengue_roll2_mean` dan `dengue_lag1`), faktor cuaca memegang peran signifikan dalam pembagian partisi pohon, terutama **kelembapan udara rata-rata 2 bulan lalu (`RH_avg_roll2_mean`)**, **penyinaran matahari lag 2 (`ss_lag2`)**, dan **hari hujan lag 2 (`rain_days_roll2_mean`)**. Ini membuktikan secara empiris hipotesis jeda waktu biologis 1-2 bulan.
3. **Konteks Komparasi terhadap Baseline:** Model Naive mencatat metrik error yang lebih rendah pada partisi validasi (RMSE `172,51` vs `248,11`). Hal ini terjadi karena periode validasi (April 2020 - Mei 2022) bertepatan dengan masa pandemi COVID-19 (PSBB/PPKM), di mana dinamika kasus DBD di DKI Jakarta berada pada tingkat sangat rendah dan landai (tanpa gelombang epidemi besar), sehingga tebakan *persistence* ($\hat{y}_t = y_{t-1}$) secara alami menghasilkan galat kecil. Namun, model XGBoost membuktikan kemampuannya mengintegrasikan dinamika cuaca riil yang menjadi modal krusial untuk mengantisipasi gelombang lonjakan kasus saat diuji pada *Test Set* (KLB April 2024).

---

## REPRODUCIBILITY & STRUKTUR REPOSITORI

### Struktur Folder Proyek

```text
project/
├── data/                      # Dataset lokal (di-ignore Git sesuai pedoman Bab 10.1)
│   ├── raw/                   # Sumber mentah (BMKG 2010-2020, 2021-2024, OpenDengue)
│   ├── merged/                # Hasil integrasi harian (5.265 x 18) & bulanan referensi
│   └── processed/             # Output Bab 5.4: train/val/test CSV, scaler, metadata
├── notebooks/
│   ├── 01_learning_problem_eda.ipynb   # [L] Data Understanding & EDA (Bab 4.1-4.4)
│   ├── 02_data_preparation.ipynb       # [L] Data Preparation (Bab 5.1-5.4)
│   ├── 03_model_design_baseline_ml.ipynb # [M] Model 1 - Baseline (Bab 6.1)
│   └── 03_model_design_advanced_ml.ipynb # [M] Model 2 - Advanced XGBoost (Bab 6.2)
├── src/
│   └── build_dataset.py       # Skrip integrasi & unduh fallback dataset
├── models/
│   ├── .gitkeep
│   ├── baseline_model.pkl              # Artefak model baseline terlatih (Bab 6.1)
│   ├── xgboost_best.pkl                # Artefak model XGBoost terbaik terlatih (Bab 6.2)
│   └── xgboost_best.json               # Konfigurasi JSON model XGBoost (Bab 6.2)
├── reports/
│   └── figures/               # Grafik PNG hasil eksekusi notebook (fig_01 - fig_10)
├── .gitignore
├── requirements.txt
└── README.md
```

### Cara Menjalankan Ulang (Reproducibility)

1. Instal dependensi Python:
   ```bash
   pip install -r requirements.txt
   ```
2. Bangun dataset integrasi harian + target +2 bulan (otomatis membaca `data/raw/` atau mengunduh dari Kaggle/OpenDengue jika kosong):
   ```bash
   python src/build_dataset.py
   ```
3. Jalankan notebook secara berurutan:
   - `notebooks/01_learning_problem_eda.ipynb`
   - `notebooks/02_data_preparation.ipynb`
   - `notebooks/03_model_design_baseline_ml.ipynb`
   - `notebooks/03_model_design_advanced_ml.ipynb`

---

## DAFTAR PUSTAKA

Ichwani, A. S., & Wibawa, H. A. (2019). Prediksi angka kejadian Demam Berdarah Dengue (DBD) berdasarkan faktor cuaca menggunakan metode Extreme Learning Machine (Studi kasus Kecamatan Tembalang). *Jurnal IPTEK*, 23(1), 31-34. https://doi.org/10.31284/j.iptek.2019.v23i1.471

Syahbani, A. N., & Sukendra, D. M. (2020). Peramalan jumlah kasus Demam Berdarah Dengue berdasarkan surveilans kasus dan curah hujan. *HIGEIA Journal of Public Health Research and Development*, 4(1), 84-95. https://doi.org/10.15294/higeia.v4i1/33686

Tarmana, D. (2014). Potensi peluang Demam Berdarah Dengue (DBD) berdasarkan proyeksi perubahan iklim (Studi kasus: DKI Jakarta). *The Indonesian Journal of Infectious Disease*, 1(1), 12-19.

