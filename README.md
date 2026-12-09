# PROPOSAL MACHINE LEARNING - DATA SCIENCE

## INFORMASI PROYEK

| Komponen | Keterangan |
| :--- | :--- |
| **Judul Proyek** | Perbandingan Kinerja Naive Baseline, XGBoost, dan Tabular Residual Network (Tabular ResNet) dalam Prediksi Jumlah Kasus Demam Berdarah Dengue (DBD) Berdasarkan Faktor Meteorologi di DKI Jakarta (2010-2024) |
| **Kelompok / Kelas** | Kelompok 8 / TRPL 5B |
| **Nama Mahasiswa** | 1. Habib Hajid Taqiuddin (NIM: 244311043)<br>2. Achmad Alvin Al Falah (NIM: 244311031) |
| **Program Studi** | Teknologi Rekayasa Perangkat Lunak (TRPL) |
| **Mata Kuliah** | Data Science |
| **Dosen Pengampu** | Gus Nanang Syaifuddiin, S.Kom., M.Kom. |
| **Tahun Akademik** | 2026/2027, Semester Gasal (Semester 5) |
| **Link Repository GitHub** | https://github.com/AchmadAlvin/dataScience_kelompok_8 |
| **Demo Online (Streamlit)** | https://dbd-xgboost-kelompok8.streamlit.app/ |
| **SDG yang Dipilih** | SDG 3: Kehidupan Sehat dan Sejahtera (Good Health and Well-being) |
| **Target SDG Relevan** | Target 3.3: Mengakhiri epidemi AIDS, tuberkulosis, malaria, dan penyakit tropis terabaikan serta memerangi hepatitis, penyakit yang ditularkan melalui air, dan penyakit menular lainnya. |

---

## BAB I. PENDAHULUAN

### 1.1 Latar Belakang

Demam Berdarah Dengue (DBD) merupakan salah satu penyakit menular yang masih menjadi masalah kesehatan masyarakat di Indonesia. Penyakit ini disebabkan oleh virus dengue yang ditularkan melalui gigitan nyamuk Aedes aegypti. Perkembangbiakan nyamuk dan penularan virus sangat dipengaruhi oleh kondisi lingkungan serta dinamika cuaca. Curah hujan yang tinggi menyebabkan timbulnya genangan air sebagai tempat perindukan jentik, sementara suhu udara dan kelembapan memengaruhi laju metabolisme nyamuk serta masa inkubasi virus di dalam tubuh vektor. Oleh karena itu, data cuaca historis dapat dimanfaatkan untuk menganalisis pola dan memprediksi fluktuasi jumlah kasus DBD.

Penelitian sebelumnya oleh Syahbani dan Sukendra (2020) mengenai peramalan kasus DBD di Kota Magelang menunjukkan bahwa curah hujan memiliki hubungan yang signifikan dengan angka kejadian DBD (p-value = 0,001). Namun, penelitian tersebut hanya menggunakan variabel tunggal curah hujan, sehingga belum mencakup pengaruh faktor cuaca lain seperti suhu dan kelembapan secara bersamaan.

Kajian lain oleh Tarmana (2014) di DKI Jakarta menunjukkan bahwa kenaikan suhu dan perubahan pola hujan berpotensi meningkatkan risiko kejadian DBD. Selain itu, Ichwani dan Wibawa (2019) memodelkan angka kasus DBD di Kecamatan Tembalang menggunakan metode Extreme Learning Machine (ELM) dengan input suhu, kelembapan, dan curah hujan. Hasil kedua studi tersebut mengindikasikan bahwa penggunaan beberapa variabel cuaca sekaligus memberikan informasi prediktif yang lebih baik dibandingkan variabel tunggal.

Meskipun demikian, terdapat beberapa hal yang perlu dikembangkan lebih lanjut. Pertama, sebagian besar studi terdahulu berfokus pada satu metode saja tanpa membandingkan beberapa model secara langsung pada data yang sama. Kedua, belum banyak kajian yang membandingkan performa model acuan dasar (Naive Baseline), algoritma ensemble pohon (XGBoost), dan jaringan saraf tiruan untuk data tabular (Tabular ResNet) dengan rentang observasi jangka panjang di DKI Jakarta. Ketiga, pengaruh cuaca terhadap jumlah kasus DBD memiliki jeda waktu (time lag) antara 1 hingga 2 bulan akibat siklus metamorfosis nyamuk, masa inkubasi virus, dan keterlambatan pelaporan klinis. Oleh karena itu, rekayasa fitur jeda waktu perlu diterapkan untuk menguji pengaruhnya terhadap akurasi model.

Berdasarkan permasalahan tersebut, penelitian ini bertujuan untuk membandingkan kinerja tiga model, yaitu Naive Baseline (Persistence Model), XGBoost, dan Tabular Residual Network (Tabular ResNet), dalam memprediksi jumlah kasus DBD bulanan di DKI Jakarta menggunakan integrasi data OpenDengue dan BMKG periode Januari 2010 sampai Juli 2024. Model Naive digunakan sebagai model dasar (baseline) tolok ukur tanpa fitur cuaca, XGBoost diterapkan untuk menangkap interaksi non-linear antarfaktor cuaca berbasis pohon keputusan, dan Tabular ResNet digunakan untuk memodelkan interaksi non-linear kompleks antarfitur meteorologi secara kausal berbasis arsitektur deep learning residual.

Evaluasi performa dilakukan menggunakan metrik Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), dan koefisien determinasi (R²). Pembagian data latih dan data uji dilakukan secara kronologis untuk mencegah kebocoran data (data leakage). Hasil prediksi ini diharapkan dapat menjadi rujukan sistem kewaspadaan dini bagi dinas kesehatan, serta mendukung pencapaian SDG 3 Target 3.3 dalam menanggulangi penyakit menular.

### 1.2 Rumusan Masalah

1. Bagaimana merancang, melatih, dan mengevaluasi tiga model prediksi (Naive Baseline, XGBoost, dan Tabular ResNet) pada data kasus DBD DKI Jakarta periode 2010 sampai 2024 berbasis fitur meteorologi kausal?
2. Model manakah di antara Naive Baseline, XGBoost, dan Tabular ResNet yang memberikan performa terbaik berdasarkan metrik MAE, RMSE, dan R² pada data uji kronologis?

### 1.3 Tujuan Penelitian

1. Mengolah dan menyelaraskan dataset kasus DBD bulanan dengan parameter cuaca BMKG di DKI Jakarta periode Januari 2010 sampai Juli 2024 serta membentuk fitur jeda waktu (time lag).
2. Membangun dan menguji model Naive Baseline, XGBoost, dan Tabular ResNet dengan skema pembagian data secara kronologis.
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

Pelaksanaan proyek ini mengikuti empat tahap Machine Learning Lifecycle: tahap Learning Problem (L) berfokus pada perumusan tugas regresi tabular berbasis cuaca harian untuk memprediksi total kasus DBD bulanan **2 bulan ke depan** (*lead time* `+2 bulan`) dan pemeriksaan dataset; tahap Model Design (M) menentukan formulasi tiga model (Naive Baseline, XGBoost, dan Tabular ResNet); tahap Optimization (O) mencakup pembersihan data hilang, rekayasa fitur jendela cuaca 7–60 hari, penyetelan hyperparameter, dan fungsi loss MSE; serta tahap Predict and Evaluate (P) menguji prediksi pada data uji kronologis berbasis MAE, RMSE, dan R².

### 2.2 Formulasi Learning Problem dan Spesifikasi Dataset

Rumusan teknis masalah pembelajaran mesin dan spesifikasi dataset dirangkum pada Tabel 2.1:

#### Tabel 2.1: Formulasi Learning Problem dan Spesifikasi Dataset

| Komponen Masalah | Formulasi Formal dan Spesifikasi Teknis |
| :--- | :--- |
| **Target Prediksi** | Jumlah kasus DBD bulanan pada **2 bulan ke depan** (`target_dengue_m2` pada `ym + 2 bulan`) di Provinsi DKI Jakarta berdasarkan kondisi cuaca harian terkini (`ym`). Jenis tugas adalah *Supervised Regression* berbasis *lead time* tetap (bukan peramalan *time-series* multi-tahun). |
| **Objective Matematis** | Meminimalkan fungsi loss Mean Squared Error (MSE) selama proses pelatihan model. Evaluasi akhir dihitung menggunakan metrik MAE, RMSE, dan R² pada data uji kronologis. |
| **Karakteristik Dataset** | Data sekunder integrasi surveilans kasus DBD bulanan OpenDengue DKI Jakarta dan data cuaca harian BMKG (Stasiun Kemayoran 96745 dan Tanjung Priok 96741 dari Kaggle Climate Data Daily IDN 2010-2020 serta Jakarta Dengue & Weather 2021-2024) pada resolusi **harian** dari 1 Januari 2010 sampai 31 Mei 2024 (**5.265 baris harian x 18 kolom**, dengan target kasus DBD 2 bulan ke depan `2010-03` s.d. `2024-07`). Variabel input cuaca harian mencakup Suhu (`suhu_min`, `suhu_max`, `suhu_rata2`), Kelembapan (`kelembapan`), Curah Hujan (`curah_hujan`), Penyinaran Matahari (`lama_penyinaran`), dan Kecepatan Angin (`angin_max`, `angin_rata2`) beserta ringkasan jendela 7–60 hari terakhir. |
| **Skema Partisi Data** | Data dibagi menjadi data latih (Train 70,2% / 120 bln), validasi (Validation 15,2% / 26 bln), dan uji (Test 14,6% / 25 bln) secara **kronologis berbasis blok bulan** tanpa pengacakan (*no shuffle*) agar hari-hari dalam bulan yang sama tidak terpecah dan tidak terjadi kebocoran data (*data leakage*). |

---

## BAB III. RENCANA PENDEKATAN PEMODELAN DAN EVALUASI

### 3.1 Model Baseline: Naive Forecaster (Persistence Model)

Model acuan dasar (baseline) yang digunakan adalah Naive Forecaster (Persistence Model). Pada skenario prediksi **2 bulan ke depan** dari hari observasi di bulan berjalan ($m$), laporan resmi kasus DBD bulan berjalan belum terbit sehingga angka kasus terakhir yang diketahui adalah realisasi bulan sebelumnya ($m-1$, yaitu `dengue_prev_known`). Model ini menetapkan aturan deterministik tanpa optimasi bobot bahwa perkiraan kasus DBD 2 bulan ke depan diasumsikan sama dengan kasus bulan terakhir yang diketahui:
$$\hat{y}_{m+2} = y_{m-1}$$
Hasil pengujian model dasar Naive ini menjadi tolok ukur batas bawah ilmiah (*lower-bound benchmark*): model **XGBoost** dan **Tabular ResNet** berbasis cuaca harus mampu mengungguli galat prediksi tebakan Naive sederhana ini.

### 3.2 Model Advanced Machine Learning: XGBoost Regressor

Model machine learning lanjutan yang digunakan adalah XGBoost (Extreme Gradient Boosting) Regressor. XGBoost merupakan algoritma *ensemble* berbasis pohon keputusan berulang (*gradient boosted decision trees*) yang efektif untuk data tabular multivariat. Model ini dilatih menggunakan **38 fitur meteorologi murni** (8 parameter cuaca harian + ringkasan jendela 7, 14, 30, dan 60 hari terakhir + encoding siklikal bulan, tanpa input histori kasus DBD) untuk memodelkan hubungan non-linear dan interaksi antarfaktor cuaca terhadap lonjakan kasus DBD 2 bulan ke depan.

### 3.3 Model Deep Learning: Tabular Residual Network (Tabular ResNet)

Model deep learning yang diterapkan adalah arsitektur **Tabular Residual Network (Tabular ResNet)** (*Gorishniy et al., NeurIPS 2021*). Selaras dengan pendekatan kausal pada Baseline Ridge dan XGBoost, Tabular ResNet tidak memakai *sliding window* deret waktu, melainkan memproses langsung **38 fitur cuaca & siklikal harian** (`[samples, 38]`) melalui proyeksi linear dan blok residual (*LayerNorm–Linear–SiLU–Dropout–Linear + Skip Connection*) untuk memprediksi jumlah kasus DBD **2 bulan ke depan**.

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
| `suhu_min` | Float (`float64`) | Rata-rata suhu udara minimum harian antar stasiun BMKG (°C) | `26.0`, `25.5` |
| `suhu_max` | Float (`float64`) | Rata-rata suhu udara maksimum harian antar stasiun BMKG (°C) | `32.3`, `33.4` |
| `suhu_rata2` | Float (`float64`) | Rata-rata suhu udara harian antar stasiun BMKG (°C) | `28.75`, `28.50`, `28.95` |
| `kelembapan` | Float (`float64`) | Rata-rata kelembapan udara relatif harian antar stasiun (%) | `75.0`, `72.0`, `73.0` |
| `curah_hujan` | Float (`float64`) | Rata-rata curah hujan harian antar stasiun BMKG (mm/hari) | `0.00`, `12.85`, `0.25` |
| `lama_penyinaran` | Float (`float64`) | Rata-rata durasi penyinaran matahari harian (jam/hari) | `3.15`, `5.70`, `2.85` |
| `angin_max` | Float (`float64`) | Rata-rata kecepatan angin maksimum harian antar stasiun (m/s) | `4.5`, `5.0`, `6.0` |
| `angin_rata2` | Float (`float64`) | Rata-rata kecepatan angin harian antar stasiun (m/s) | `4.0`, `2.5`, `3.5` |
| `dengue_current_month` | Float (`float64`) | Konteks EDA: total kasus DBD OpenDengue pada bulan `ym` (tidak dipakai sebagai input) | `1486.0` |
| `dengue_prev_known` | Float (`float64`) | Khusus *Naive Baseline*: total kasus DBD bulan `ym-1` yang sudah terbit sebelum hari $t$ | `807.0` |
| `target_ym` | String (`str`) | Periode bulan target 2 bulan ke depan (`ym + 2`, `2010-03` s.d. `2024-07`) | `2010-03` |
| `target_dengue_m2` | Float (`float64`) | **Target (`y`):** Total kasus DBD DKI Jakarta pada `target_ym` (+2 bulan) | `2570.0` |

### 4.3 Kondisi Data

- **Missing Values:** Pada level harian BMKG, curah hujan `curah_hujan` memiliki `264` baris kosong (`5,01%`), sedangkan 7 parameter cuaca lainnya hanya memiliki `13–22` baris kosong (`0,25%–0,42%`). Pada target `target_dengue_m2`, terdapat `90` baris kosong (`1,71%`) yang berasal dari **3 bulan terisolasi** OpenDengue (`2011-04`, `2016-02`, `2020-09`).
- **Duplicate Data:** **0 baris duplikat** dan **0 duplikat tanggal**; seluruh `5.265` hari kalender hadir berurutan.
- **Outliers:** Pemeriksaan metode IQR mendeteksi nilai ekstrem atas pada curah hujan harian `curah_hujan` (`734` hari / `14,68%`, hingga `262,25 mm`) dan target KLB `target_dengue_m2` (`241` baris / `4,66%`, puncak `3.781` kasus pada `2016-04` dan `3.164` kasus pada `2024-04`). Seluruh nilai ini valid secara meteorologis/epidemiologis sehingga **tidak dihapus**.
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

**Insight:** Curah hujan harian (`curah_hujan`) berdistribusi sangat miring ke kanan (*zero-inflated* diselingi hujan ekstrem), begitu pula target `target_dengue_m2`. Sebaliknya, `suhu_rata2` dan `kelembapan` lebih simetris. Perbedaan rentang skala antarfitur menegaskan perlunya standardisasi (`StandardScaler`).

#### Visualisasi 4: Heatmap Korelasi Cuaca Harian & Rolling (30–60 Hari) terhadap Target (+0 s.d. +3 Bulan)

![Heatmap Korelasi Lag](reports/figures/fig_04_lag_correlation_heatmap.png)

**Insight:** Cuaca 1 hari tunggal masih berisik (`curah_hujan` 1 hari hanya `0,177` pada `+2 bln`, `kelembapan` `0,362`), sedangkan ringkasan **rolling 30 hari** melonjak menjadi `kelembapan (Roll 30h) = 0,475`, `Hari Hujan (Roll 30h) = 0,458`, `total_hujan (Roll 30h) = 0,422`, dan `lama_penyinaran (Roll 30h) = -0,394`. Pada horizon **`+2 bulan`**, korelasi kasus DBD terakhir yang diketahui (`DBD Terakhir ym-1`) turun menjadi **`0,322`** — lebih lemah dibanding fitur cuaca!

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
1. **Cuaca Harian Hari-$t$ (`8` fitur):** `suhu_min`, `suhu_max`, `suhu_rata2`, `kelembapan`, `curah_hujan`, `lama_penyinaran`, `angin_max`, `angin_rata2`.
2. **Jendela 7 Hari (`6` fitur):** `suhu_rata2_7hari`, `kelembapan_rata2_7hari`, `total_hujan_7hari`, `hari_hujan_7hari`, `penyinaran_rata2_7hari`, `angin_rata2_7hari`.
3. **Jendela 14 Hari (`6` fitur):** `suhu_rata2_14hari`, `kelembapan_rata2_14hari`, `total_hujan_14hari`, `hari_hujan_14hari`, `penyinaran_rata2_14hari`, `angin_rata2_14hari`.
4. **Jendela 30 Hari (`8` fitur):** `suhu_min_rata2_30hari`, `suhu_max_rata2_30hari`, `suhu_rata2_30hari`, `kelembapan_rata2_30hari`, `total_hujan_30hari`, `hari_hujan_30hari`, `penyinaran_rata2_30hari`, `angin_rata2_30hari`.
5. **Jendela 60 Hari (`8` fitur):** `suhu_min_rata2_60hari`, `suhu_max_rata2_60hari`, `suhu_rata2_60hari`, `kelembapan_rata2_60hari`, `total_hujan_60hari`, `hari_hujan_60hari`, `penyinaran_rata2_60hari`, `angin_rata2_60hari`.
6. **Siklikal Bulan (`2` fitur):** `bulan_sin` dan `bulan_cos`.

Dua bulan pertama (`2010-01` s.d. `2010-02`) berperan sebagai *warm-up* jendela 60 hari sehingga menghasilkan **5.206 sampel harian efektif (`171` bulan lengkap: `2010-03-01` s.d. `2024-05-31`)** dengan `0` missing value. Kolom `dengue_prev_known` disimpan terpisah hanya untuk *Naive Baseline*.

### 5.3 Data Transformation

- **Cyclical Encoding (`bulan_sin`, `bulan_cos`):** Menjaga kontinuitas jarak bulan Desember (`12`) dan Januari (`1`) pada lingkaran satuan `[-1, 1]`.
- **Standardization (`StandardScaler`):** Menyetarakan skala seluruh 38 fitur numerik (`total_hujan_60hari` `0–1.898,95 mm` vs `angin_rata2` `0–6,50 m/s` dan `bulan_sin` `[-1, 1]`). Proses `.fit()` dilakukan **eksklusif pada `X_train`** setelah proses *splitting*.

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
- **Alasan Pemilihan:** Tolok ukur batas bawah (*lower-bound benchmark*) tanpa memakai fitur cuaca. Pada horizon `+2 bulan`, korelasi `dengue_prev_known` (`0,322`) lebih lemah daripada fitur cuaca, sehingga memberi pembanding yang jelas bagi **XGBoost** dan **Tabular ResNet**.

#### 6.1.2 Hypothesis Space & Inductive Bias
- **Model Family / Arsitektur:** *Non-parametric persistence heuristic* (model deterministik tanpa parameter bobot bebas).
- **Hypothesis Space ($\mathcal{H}$):** $\mathcal{H} = \lbrace f(x_t) = y_{m-1} \rbrace$ (*singleton*, dimensi VC = 0, memetakan kolom `dengue_prev_known`). Model sepenuhnya mengabaikan seluruh **38 fitur cuaca harian, *rolling* cuaca 7–60 hari, dan kalender**.
- **Inductive Bias / Asumsi:** Mengasumsikan tingkat kasus DBD statis selama 3 bulan antara bulan laporan terakhir ($m-1$) dan bulan target ($m+2$).
- **Implikasi terhadap Data:** Mengalami **keterlambatan fase 3 bulan** saat perubahan musim dan lonjakan kasus, sehingga menjadi justifikasi perlunya model multivariat berbasis cuaca (**XGBoost** & **Tabular ResNet**).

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
3. Kesenjangan besar ini memberi landasan empiris yang kuat bagi **Model 2 (XGBoost Regressor)** dan **Model 3 (Tabular ResNet)** untuk memanfaatkan **38 fitur cuaca harian & *rolling* 7–60 hari** guna mengantisipasi lonjakan DBD 2 bulan lebih awal.

#### 6.1.6 Eksperimen Tuning Varian Baseline pada Hold-out Validation Set (Minggu 4)

Detail kode dan kurva tuning baseline tersedia pada [`notebooks/04_tuning_baseline_ml.ipynb`](notebooks/04_tuning_baseline_ml.ipynb). Mengikuti metode evaluasi **Hold-out Validation Set (`val.csv`, `791` baris)** yang sama dengan Bab 6.1 (tanpa `TimeSeriesSplit`), dilakukan eksperimen `GridSearchCV` (`PredefinedSplit`) pada dua varian baseline sederhana:

| Varian Model Baseline | Konfigurasi / Tuning | Train R² | Val MAE | Val RMSE | Val R² |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1. Naive Persistence Asli** | `alpha = 1,0` (tanpa parameter) | `-0,3911` | **`244,91`** | `357,55` | `-0,4102` |
| **2. Damped Persistence (Tuned)** | `GridSearchCV` (`alpha = 0,70`) | `-0,0277` | `248,16` | **`327,19`** | **`-0,1809`** |
| **3. Ridge Cuaca (Sebelum Tuning)** | `ridge__alpha = 1,0` (`38` fitur cuaca) | `0,5032` | `739,95` | `843,51` | `-6,8485` |
| **4. Ridge Cuaca (Tuned)** | `GridSearchCV` (`ridge__alpha = 50.000`) | `0,2195` | `422,99` | `479,61` | `-1,5374` |

![Kurva Tuning Baseline](reports/figures/fig_13_baseline_tuning_curves.png)

![Perbandingan RMSE Baseline Sebelum vs Sesudah Tuning](reports/figures/fig_14_baseline_tuning_comparison.png)

- **Temuan:** Tuning $\alpha = 0,70$ pada *Damped Persistence* memangkas `Val RMSE` sebesar **`8,5%`** (dari `357,55` menjadi `327,19`). Pada pembanding linear multivariat (`Ridge`), regularisasi L2 optimal `alpha = 50.000` mengatasi multikolinearitas fitur *rolling* dan menurunkan `Val RMSE` sebesar **`43,1%`** (dari `843,51` menjadi `479,61`). Ridge unggul tipis pada `Val RMSE` (`479,61` vs `487,94`), tetapi XGBoost `RandomizedSearchCV` lebih rendah pada `Val MAE` (`412,22` vs `422,99`), sehingga hasil keduanya bercampur dan tidak bisa disebut Ridge tertinggal secara keseluruhan.

### 6.2 Model 2 — ML / Advanced Model

Detail perancangan, implementasi, *hyperparameter tuning*, dan evaluasi model Machine Learning lanjutan pada **skema dataset harian (`3.653 / 791 / 762` baris, `38` fitur cuaca, target `target_dengue_m2`)** tersedia pada [`notebooks/03_model_design_advanced_ml.ipynb`](notebooks/03_model_design_advanced_ml.ipynb).

#### 6.2.1 Deskripsi Model [M]
- **Nama Model:** XGBoost Regressor (`xgboost.XGBRegressor`)
- **Teori Singkat:** XGBoost (Extreme Gradient Boosting) adalah algoritma *ensemble* berbasis pohon keputusan berulang (*gradient boosted decision trees*). Algoritma ini meminimalkan fungsi *loss* (Mean Squared Error) secara aditif pada setiap iterasi menggunakan pendekatan ekspansi deret Taylor orde kedua (gradien orde pertama $g_i$ dan hessian orde kedua $h_i$). Setiap pohon baru dilatih untuk memprediksi residual galat dari gabungan pohon sebelumnya:
  $$\hat{y}_i^{(t)} = \hat{y}_i^{(t-1)} + f_t(x_i)$$
- **Alasan Pemilihan:** Dinamika penyebaran DBD 2 bulan ke depan (`target_dengue_m2`) dipengaruhi oleh interaksi multivariat non-linear yang kompleks antarparameter cuaca harian dan akumulasi jendela 7–60 hari (curah hujan, hari hujan, suhu minimum/maksimum, dan kelembapan). XGBoost sangat unggul dalam memodelkan interaksi non-linear pada data tabular tanpa memerlukan asumsi normalitas distribusi, memiliki efisiensi komputasi tinggi pada `3.653` baris latih, serta mengintegrasikan regularisasi matematis untuk mencegah *overfitting*.
- **Keunggulan:**
  1. Mampu menangkap interaksi fitur non-linear orde tinggi antarfaktor meteorologi harian dan jendela *rolling* 7–60 hari secara otomatis.
  2. Dilengkapi fungsi regularisasi L1 (*Lasso / reg_alpha*), L2 (*Ridge / reg_lambda*), dan pembatasan bobot daun (`min_child_weight`) bawaan untuk meredam *overfitting* pada target bulanan yang berulang per blok bulan.
  3. Menyediakan estimasi kepentingan fitur (*Feature Importance / Gain*) secara transparan untuk interpretabilitas epidemiologis.
- **Kelemahan:**
  1. Secara inheren memperlakukan baris data sebagai tabular independen, sehingga memori sekuensial antarhari harus direkayasa secara eksplisit melalui fitur *rolling* 7, 14, 30, dan 60 hari.
  2. Rentan menghafal pola cuaca harian spesifik dalam blok bulan yang sama (`overfitting`) apabila kedalaman pohon (*max_depth*) dan `min_child_weight` tidak dibatasi.
  3. Tidak dapat mengekstrapolasi pergeseran rezim non-meteorologis (seperti penurunan pelaporan/mobilitas akibat kebijakan PSBB COVID-19) apabila hanya menggunakan input cuaca tanpa fitur autoregresif kasus.

#### 6.2.2 Hypothesis Space & Inductive Bias [M]
- **Model Family / Arsitektur:** Ansambel Pohon Keputusan Berulang (*Gradient Boosted Regression Trees*).
- **Hypothesis Space ($\mathcal{H}$):** Himpunan fungsi aditif konstan bertingkat (*piecewise constant functions*) yang dibentuk dari penjumlahan sejumlah $K$ pohon regresi:
  $$\mathcal{H} = \left\lbrace f(x) = \sum_{k=1}^K f_k(x) \;\middle|\; f_k \in \mathcal{F} \right\rbrace$$
  Ruang hipotesis ini mempartisi ruang fitur `38` dimensi cuaca & siklikal bulan secara ortogonal menjadi daerah-daerah hiper-persegi untuk memodelkan interaksi non-linear antarfaktor meteorologi.
- **Inductive Bias / Asumsi:**
  1. Target kontinu (`target_dengue_m2`) dapat didekati secara optimal melalui kombinasi aditif dari pemisahan ambang batas (*threshold splits*) ortogonal.
  2. Koreksi residual berurutan (*boosting*) dengan tingkat pembelajaran kecil (*shrinkage / learning rate*) menghasilkan generalisasi yang lebih baik daripada menumbuhkan satu pohon dalam.
  3. Struktur pohon yang lebih dangkal (*shallow trees*) dengan batas minimum sampel daun besar (`min_child_weight`) dan penalti L1/L2 lebih disukai (prinsip *Occam's Razor*).
- **Perbandingan dengan Baseline:**
  Baseline Naive Forecaster hanya menyalin angka kasus terakhir yang diketahui (`dengue_prev_known`) tanpa parameter bebas dan mengabaikan seluruh `38` variabel meteorologi. Sebaliknya, XGBoost secara aktif mengekstrak sinyal biologis murni dari `38` fitur cuaca harian dan jendela 7–60 hari (seperti akumulasi hari hujan 30 hari `hari_hujan_30hari` dan suhu/kelembapan 30–60 hari terakhir) guna mengestimasi risiko kasus DBD 2 bulan ke depan.

#### 6.2.3 Implementasi Ringkas [M]
Model diinisialisasi dan dilatih pada `38` fitur cuaca (`feature_metadata.json`, tanpa `dengue_prev_known`) menggunakan interface scikit-learn dari `xgboost`:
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

Detail eksperimen *hyperparameter tuning* dan analisis kontrol *overfitting* (Minggu 4) tersedia pada [`notebooks/04_tuning_advanced_ml.ipynb`](notebooks/04_tuning_advanced_ml.ipynb).

- **Parameter Awal (Default):** `n_estimators=100`, `max_depth=6`, `learning_rate=0.1`, `min_child_weight=1`, `reg_alpha=0.0`, `reg_lambda=1.0`.
- **Metode Pengujian (Selaras dengan Baseline Non-Time Series):** Mengikuti pendekatan regresi kausal berbasis `38` parameter meteorologi dan protokol pengujian pada `03_model_design_baseline_ml.ipynb`, seluruh evaluasi dilakukan secara langsung pada **Hold-out Validation Set (`val.csv`, `791` baris / `26` bulan target)** melalui `PredefinedSplit` (tanpa `TimeSeriesSplit`). Data uji (`test.csv`, `762` baris) tetap dikunci rapat.
- **Metode Tuning 1 — `GridSearchCV` (`432` kombinasi pada Hold-out Validation):**
  - *Search Space:* `n_estimators` `[30, 50, 100]`, `max_depth` `[2, 3, 4]`, `learning_rate` `[0.03, 0.05, 0.1]`, `min_child_weight` `[20, 30]`, `subsample` `[0.8]`, `colsample_bytree` `[0.8, 1.0]`, `reg_alpha` `[1.0, 5.0]`, `reg_lambda` `[10.0, 50.0]`.
  - *Best Parameters:* `max_depth=4`, `n_estimators=30`, `learning_rate=0.03`, `min_child_weight=20`, `subsample=0.8`, `colsample_bytree=1.0`, `reg_alpha=5.0`, `reg_lambda=50.0`.
- **Metode Tuning 2 — `RandomizedSearchCV` (`60` iterasi kontinu/acak pada Hold-out Validation):**
  - *Search Space:* `n_estimators` `randint(20, 120)`, `max_depth` `[2, 3, 4, 5]`, `learning_rate` `uniform(0.01, 0.09)`, `min_child_weight` `randint(15, 65)`, `subsample` `uniform(0.65, 0.35)`, `colsample_bytree` `uniform(0.65, 0.35)`, `reg_alpha` `[0.5, 1.0, 5.0, 10.0]`, `reg_lambda` `[10.0, 25.0, 50.0, 100.0]`.
  - *Best Parameters:* `max_depth=5`, `n_estimators=23`, `learning_rate=0.0307`, `min_child_weight=33`, `subsample=0.8759`, `colsample_bytree=0.9525`, `reg_alpha=5.0`, `reg_lambda=100.0`.
- **Perbandingan Skor Sebelum vs Sesudah Tuning (Hold-out Validation Set):**

| Tahap / Metode | Konfigurasi Utama | Train R² | Val MAE | Val RMSE | Val R² | Val MAPE (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Sebelum Tuning (Default)** | `depth=6, n=100, lr=0.1, mcw=1, reg_a=0, reg_l=1` | `0,9969` | `584,02` | `755,13` | `-5,2900` | `390,31%` |
| **GridSearchCV (Hold-out Val)** | `depth=4, n=30, lr=0.03, mcw=20, reg_a=5, reg_l=50` | `0,4829` | `429,19` | `515,64` | `-1,9329` | `363,75%` |
| **RandomizedSearchCV (Hold-out Val)** | `depth=5, n=23, lr=0.0307, mcw=33, reg_a=5, reg_l=100` | **`0,4062`** | **`412,22`** | **`487,94`** | **`-1,6263`** | **`358,17%`** |

![Perbandingan Skor Validation Set XGBoost](reports/figures/fig_12_xgboost_tuning_comparison.png)

#### 6.2.5 Kontrol Overfitting [O]
Karena setiap bulan target (`target_dengue_m2`) diulang pada ~30 baris harian, XGBoost default sangat rentan menghafal fluktuasi cuaca harian spesifik di masa latih (`Train R² = 0,9969`, `Val RMSE = 755,13`). Risiko *overfitting* dikendalikan secara sistematis melalui empat mekanisme yang diverifikasi langsung pada *Train* vs *Hold-out Validation Set*:
1. **Pembatasan Jumlah Estimator & Laju Belajar Kecil (`n_estimators=23–30`, `learning_rate=0,03`):** Kurva pengujian menunjukkan bahwa menambah pohon di atas `20–30` terus menekan `Train RMSE` (`532,0` $\to$ `224,0`) tetapi menaikkan `Val RMSE` (`477,0` $\to$ `691,7`), sehingga pembatasan pohon krusial untuk mencegah *overfitting*.
2. **Batas Minimum Bobot Daun (`min_child_weight=20–33`):** Memastikan setiap daun mewakili minimal ~1 blok bulan observasi harian dan tidak memecah hari-hari individual.
3. **Subsampling Baris & Fitur (`subsample=0,80–0,88`, `colsample_bytree=0,95–1,0`):** Mendiversifikasi struktur antar-pohon untuk mereduksi variansi model.
4. **Regularisasi L1 & L2 Kuat (`reg_alpha=5,0`, `reg_lambda=50,0–100,0`):** Kurva regularisasi L2 membuktikan peningkatan `reg_lambda` dari `1,0` ke `200,0` secara konsisten menurunkan `Val RMSE` dari `594,5` menjadi `511,1` dan menyempitkan kesenjangan *Train–Validation*.

![Kurva Kontrol Overfitting XGBoost](reports/figures/fig_11_xgboost_overfitting_control.png)

#### 6.2.6 Hasil Evaluasi Model Advanced pada Validation Set [O → P]
Evaluasi dilakukan secara eksklusif pada **Validation Set (`791` baris harian / `26` bulan target `2020-05` s.d. `2022-06`)** dengan **Test Set (`762` baris) tetap terkunci**:

![Prediksi XGBoost vs Aktual](reports/figures/fig_08_xgboost_val_predictions.png)

![Analisis Feature Importance XGBoost](reports/figures/fig_09_xgboost_feature_importance.png)

![Analisis Residual Error XGBoost](reports/figures/fig_10_xgboost_residual_analysis.png)

**Temuan Kunci Pemodelan Advanced:**
1. **Keberhasilan Pengendalian Overfitting:** Penyetelan hyperparameter memangkas **Val RMSE sebesar `31,7%`** (dari `755,13` menjadi `515,64` kasus via `GridSearchCV`, atau `487,94` via `RandomizedSearchCV`; dan `505,38` kasus pada rata-rata agregasi bulanan `GridSearchCV`) dan **Val MAE sebesar `26,5%`** (dari `584,02` menjadi `429,19` / `412,22` kasus).
2. **Validasi Siklus Biologis Cuaca (*Feature Importance*):** Fitur meteorologi paling dominan berdasarkan *Average Gain* adalah **`hari_hujan_30hari`**, **`suhu_min_rata2_60hari`**, **`kelembapan_rata2_14hari`**, **`suhu_rata2_60hari`**, dan **`kelembapan_rata2_7hari`**. Ini membuktikan bahwa XGBoost murni memanfaatkan dinamika cuaca 7–60 hari sebagai sinyal prediktor 2 bulan ke depan.
3. **Penjelasan Ilmiah Pergeseran Distribusi (*COVID-19 Regime Shift*):** Nilai $R^2$ validasi yang masih negatif (`-1,9329`) terjadi karena rata-rata kasus pada *Training Set* (2010–2020) adalah **`718,62` kasus/bulan**, sedangkan *Validation Set* (Mei 2020 – Juni 2022) jatuh tepat di masa pandemi COVID-19 (PSBB/PPKM) ketika kasus turun separuhnya menjadi **`362,84` kasus/bulan** (bahkan 36–77 kasus pada akhir 2020). Karena XGBoost memprediksi murni dari `38` fitur cuaca tanpa mengetahui `dengue_prev_known`, model tetap memproyeksikan risiko musim hujan normal Jakarta (korelasi arah musiman bulanan positif: `Pearson r = 0,2692`), yang berpotensi sangat berguna saat menghadapi rezim pasca-pandemi/KLB pada *Test Set* (`2022-07` s.d. `2024-07`).

### 6.3 Model 3 - Deep Learning: Tabular Residual Network (Tabular ResNet) `[M + O]`

Detail kode dan output tersedia pada [`notebooks/04_deep_learning_design.ipynb`](notebooks/04_deep_learning_design.ipynb) dan [`notebooks/05_deep_learning_optimization.ipynb`](notebooks/05_deep_learning_optimization.ipynb).

#### 6.3.1 Deskripsi Model `[M]`

- **Nama Model:** `DengueTabularResNet`, yaitu Tabular Residual Network untuk regresi tabular.
- **Jenis Deep Learning:** [x] Multilayer Perceptron dengan koneksi residual (MLP-ResNet).
- **Alasan Pemilihan:**
  1. Baseline dan XGBoost memakai vektor 38 fitur cuaca pada hari $t$. Model deep learning memakai input yang sama agar perbandingan setara.
  2. Koneksi residual menjaga sinyal linear dari fitur dominan sambil mempelajari interaksi non-linear antarfitur cuaca.
  3. Model dibuat kecil dan diberi LayerNorm, SiLU, dropout, serta weight decay agar tidak mudah menghafal data.
  4. Target tetap satu skalar kasus DBD bulan $t+2$, bukan peramalan rekursif multi-langkah.

#### 6.3.2 Arsitektur, Hypothesis Space & Inductive Bias `[M]`

- **Model family:** Tabular Residual Network dengan urutan Input Linear, ResNetBlock, Head LayerNorm, SiLU, dan Output Linear.
- **Hypothesis Space:** himpunan fungsi kontinu terregularisasi dari vektor 38 dimensi ke satu nilai kasus:
  $$\mathcal{H}=\left\lbrace f_\theta:\mathbb{R}^{38}\rightarrow\mathbb{R}\;\middle|\;\theta\in\Theta\right\rbrace$$
- **Inductive Bias:**
  1. Setiap baris harian diperlakukan sebagai vektor tabular. Efek akumulasi cuaca sudah diringkas oleh fitur rolling 7 sampai 60 hari pada Bab 5.
  2. Skip connection menjaga aliran gradien dan mempertahankan komponen linear fitur utama.
  3. LayerNorm dan SiLU menstabilkan aktivasi pada fitur curah hujan yang banyak bernilai nol.

| Layer | Konfigurasi | Output Shape | Parameter |
|---|---|---:|---:|
| Input | 38 fitur cuaca | `(batch, 38)` | 0 |
| Input Projection | Linear 38 ke 16 | `(batch, 16)` | 624 |
| Residual Block 1 | LayerNorm, Linear 16 ke 16, SiLU, Dropout 0.3, Linear 16 ke 16, Dropout 0.3, skip | `(batch, 16)` | 576 |
| Head Norm dan Act | LayerNorm, SiLU | `(batch, 16)` | 32 |
| Output Head | Linear 16 ke 1 | `(batch, 1)` | 17 |
| **Total** | | | **1.249** |

#### 6.3.3 Input & Preprocessing Khusus `[M]`

- **Input shape:** `(samples, 38)`, langsung berupa 38 fitur tabular tanpa sliding window.
- **Standardisasi fitur:** memakai `StandardScaler` yang sudah di-fit pada data training di Bab 5.3. File `train_scaled.csv` dan `val_scaled.csv` dipakai langsung tanpa fit ulang.
- **Standardisasi target:** `StandardScaler` di-fit hanya pada target training, lalu prediksi dikembalikan ke satuan kasus sebelum metrik dihitung.
- **Augmentasi:** tidak dipakai karena data cuaca dan target bulanan bersifat tetap.
- **Anti-leakage:** tidak ada pencampuran baris antar split. Test set tidak dimuat pada notebook 04 dan 05.

#### 6.3.4 Optimization: Konfigurasi Training `[O]`

Konfigurasi final dipilih dari empat eksperimen pada validation set. Tabel konfigurasi:

| Komponen | Nilai |
|---|---|
| Optimizer | AdamW |
| Learning rate | `5e-5` |
| Weight decay | `0.1` |
| Loss | MSE pada target terstandardisasi |
| Batch size | `64` |
| Epoch maksimum | `50` |
| Epoch minimum | `10` |
| Early stopping | patience `12`, `min_delta=1e-4`, bobot terbaik dipulihkan |
| Scheduler | `ReduceLROnPlateau`, factor `0.5`, patience `5` |
| Dropout | `0.3` |
| Device | CPU |
| Platform | Windows 11, PyTorch `2.14.1+cpu` |

#### 6.3.5 Implementasi `[M + O]`

Model didefinisikan sebagai `nn.Module` PyTorch. Blok residual menghitung `x + Block(x)`, dengan `Block` berisi LayerNorm, dua Linear, SiLU, dan dua Dropout.

```python
class ResNetBlock(nn.Module):
    def __init__(self, d_model=16, dropout=0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.block(x)


class DengueTabularResNet(nn.Module):
    def __init__(self, n_features=38, d_model=16, n_blocks=1, dropout=0.3):
        super().__init__()
        self.input_layer = nn.Linear(n_features, d_model)
        self.blocks = nn.ModuleList([ResNetBlock(d_model, dropout) for _ in range(n_blocks)])
        self.head_norm = nn.LayerNorm(d_model)
        self.head_act = nn.SiLU()
        self.head_out = nn.Linear(d_model, 1)

    def forward(self, x):
        h = self.input_layer(x)
        for block in self.blocks:
            h = block(h)
        h = self.head_act(self.head_norm(h))
        return self.head_out(h).squeeze(-1)
```

Training memakai `MSELoss`, `AdamW`, early stopping, dan `ReduceLROnPlateau`. Waktu training diukur dengan `time.perf_counter` dan hanya mencakup proses training.

#### 6.3.6 Training Process & Diagnosis Optimasi `[O]`

Empat konfigurasi dijalankan pada validation set yang sama. Pemilihan model memakai MAE validasi sebagai acuan utama dan RMSE sebagai pembanding. E1 memakai konfigurasi yang sama dengan notebook 04. Angka pada tabel ini berasal dari eksekusi ulang di notebook 05, sehingga berbeda sedikit dari hasil notebook 04. Waktu training diukur dengan `time.perf_counter` pada CPU dan dapat berbeda sedikit antar eksekusi karena bergantung pada beban mesin.

| Eksperimen | LR | Dropout | d_model | Batch | Parameter | Epoch | Best epoch | Train MAE | Val MAE | Val RMSE | Val R2 | Waktu (detik) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | `5e-5` | 0.3 | 16 | 64 | 1.249 | 18 | 6 | 392,86 | **371,30** | **434,26** | **-1,0802** | 5,50 |
| E2 | `1e-4` | 0.3 | 16 | 64 | 1.249 | 15 | 3 | 392,27 | 372,37 | 435,99 | -1,0968 | 4,60 |
| E3 | `5e-5` | 0.5 | 16 | 64 | 1.249 | 18 | 6 | 397,07 | 375,99 | 439,10 | -1,1268 | 5,37 |
| E4 | `5e-5` | 0.3 | 32 | 32 | 3.521 | 14 | 2 | 380,36 | 469,66 | 562,77 | -2,4936 | 7,35 |

![Loss dan MAE per Epoch Model Terbaik](reports/figures/fig_16_resnet_optimization_loss.png)

![Perbandingan Validation antar Eksperimen](reports/figures/fig_17_resnet_optimization_comparison.png)

**Hasil model terbaik (E1):**

| Evaluasi | MAE | RMSE | R2 | MAPE |
|---|---:|---:|---:|---:|
| Training | 392,86 | 544,09 | 0,1863 | 110,97% |
| Validation harian | 371,30 | 434,26 | -1,0802 | 305,43% |
| Validation bulanan | 362,08 | 424,70 | -0,9797 | 302,59% |

**Diagnosis:**
1. **Learning rate.** E2 dengan `1e-4` mencapai bobot terbaik lebih cepat, pada epoch 3, tetapi MAE validasi sedikit lebih tinggi. `5e-5` pada E1 memberi hasil akhir yang lebih baik dan kurva validasi lebih stabil.
2. **Dropout.** E3 dengan dropout 0.5 menaikkan MAE validasi menjadi 375,99. Dropout 0.3 sudah cukup untuk model kecil ini.
3. **Kapasitas model.** E4 dengan `d_model=32` dan batch 32 menambah parameter menjadi 3.521, tetapi MAE validasi naik ke 469,66 dan R2 turun ke -2,4936. Bobot terbaik hanya pada epoch 2. Kapasitas tambahan tidak membantu karena data efektif hanya sekitar 120 bulan.
4. **Konvergensi.** E1 mencapai val loss terendah pada epoch 6. Setelah itu val loss naik dan early stopping aktif pada epoch 18. Menambah epoch tidak memperbaiki hasil.
5. **Overfitting dan pergeseran distribusi.** Train MAE 392,86 dan validation MAE 371,30. Nilai validasi lebih rendah karena rata-rata kasus validation jauh lebih kecil akibat COVID-19, bukan karena model lebih akurat. R2 train 0,1863 dan R2 validation -1,0802 menunjukkan model tidak mengikuti level kasus pada periode validation.
6. **Kesimpulan.** E1 dipakai sebagai model final. Learning rate lebih tinggi mempercepat konvergensi tetapi tidak memperbaiki MAE. Dropout lebih besar dan model lebih lebar tidak membantu. Perbaikan berikutnya perlu menyasar pergeseran distribusi, bukan menambah kapasitas model.

#### 6.3.7 Model Summary

Model terbaik tersimpan di [`models/resnet_best.pt`](models/resnet_best.pt). Ringkasan arsitektur tersimpan di [`reports/resnet_best_model_summary.txt`](reports/resnet_best_model_summary.txt).

```text
Model: DengueTabularResNet (PyTorch)
======================================================================
Layer (type)                              Output Shape         Param #
----------------------------------------------------------------------
Input (38 tabular)                        (None, 38)                 0
Input Linear (38 -> 16)                   (None, 16)               624
ResNetBlock 1 (LN + 2xLinear + SiLU)      (None, 16)               576
Head LayerNorm + SiLU                     (None, 16)                32
Output Linear (16 -> 1)                   (None, 1)                17
======================================================================
Total params: 1,249
Trainable params: 1,249
Non-trainable params: 0
Residual blocks: 1
======================================================================
```

---

## BAB VII. EVALUATION `[P]`

Detail kode, metrik harian & bulanan, contoh prediksi *Test Set*, dan eksperimen iterasi tersedia pada [`notebooks/06_evaluation_test.ipynb`](notebooks/06_evaluation_test.ipynb) serta arsip JSON [`reports/test_evaluation_results.json`](reports/test_evaluation_results.json).

### 7.1 Metrik Evaluasi

Karena tugas penelitian berupa **regresi kontinu** untuk memprediksi jumlah kasus DBD bulanan 2 bulan ke depan (`target_dengue_m2`), evaluasi menggunakan kombinasi **4 metrik regresi standar + 1 korelasi arah**:
- **MAE (*Mean Absolute Error*, satuan: kasus):** mengukur rata-rata selisih absolut prediksi vs aktual sehingga langsung bermakna operasional bagi dinas kesehatan.
- **RMSE (*Root Mean Squared Error*, satuan: kasus):** memberi penalti lebih besar pada kesalahan ekstrem (misalnya lonjakan KLB 2024) dan selaras langsung dengan fungsi *loss* pelatihan `MSE` (Bab 2.2).
- **$R^2$ (*Koefisien Determinasi*):** mengukur seberapa jauh model mengungguli tebakan rata-rata konstan ($R^2 = 0$), krusial untuk mendeteksi pergeseran rezim (*regime shift*).
- **MAPE (*Mean Absolute Percentage Error*, %):** mengukur galat relatif terhadap nilai aktual.
- **Pearson $r$ (harian & bulanan):** mengukur keselarasan arah fluktuasi musiman antara sinyal prediksi dan kasus aktual.

**Justifikasi pemilihan metrik:** Selaras dengan *Objective* di Bab 2.2 (meminimalkan `MSE`) dan tujuan di Bab 1.3 serta Bab 3.4. Satu metrik saja tidak cukup: MAE menyamarkan kegagalan fatal pada puncak KLB; RMSE terlalu sensitif pada sedikit bulan ekstrem; sedangkan $R^2$ dapat bernilai negatif saat terjadi pergeseran level pandemi meskipun model tetap menangkap arah musiman (terbaca lewat Pearson $r$).

### 7.2 Hasil Evaluasi Model (pada Test Set)

> *Semua prediksi dievaluasi pada **Test Set** (`data/processed/test.csv` dan `test_scaled.csv`: `762` baris harian / `25` bulan target `2022-07` s.d. `2024-07`, rata-rata `739,38` kasus/bulan) yang tidak pernah dipakai saat training maupun tuning (dievaluasi sekali untuk model terbekukan Bab 6).*

#### 7.2.1 Model 1 (Baseline)

Evaluasi dilakukan pada Baseline utama Bab 6.1 (**Naive Persistence**) dan varian hasil tuning Bab 6.1.6 (**Damped Persistence** `alpha=0,70` & pembanding linear **Ridge Cuaca Tuned** `alpha=50.000`):

```text
Model 1a — Naive Persistence (alpha=1,0):
- Test MAE  : 578,99 kasus
- Test RMSE : 1.017,11 kasus
- Test R²   : -0,5894
- Test MAPE : 71,49%
- Pearson r : 0,0618 (harian) | 0,0602 (bulanan)

Model 1b — Damped Persistence Tuned (alpha=0,70):
- Test MAE  : 535,56 kasus | Test RMSE: 908,64 kasus | Test R²: -0,2685 | MAPE: 80,87%

Model 1c — Ridge Cuaca Tuned (alpha=50.000, 38 fitur cuaca):
- Test MAE  : 511,03 kasus | Test RMSE: 746,37 kasus | Test R²: +0,1441 | MAPE: 103,79% | r bulanan: 0,5463
```

#### 7.2.2 Model 2 (Advanced/ML — XGBoost Tuned)

```text
Model 2 — XGBoost Tuned (RandomizedSearchCV, 38 fitur cuaca):
- Test MAE  : 480,51 kasus (bulanan: 474,67 kasus)
- Test RMSE : 724,64 kasus (bulanan: 720,13 kasus)
- Test R²   : +0,1932 (bulanan: +0,2108)
- Test MAPE : 99,71%
- Pearson r : 0,5026 (harian) | 0,5834 (bulanan)
```

![Feature Importance Model 2 dan Model 3](reports/figures/fig_19_test_xgb_feature_importance.png)

*Feature Importance (`Gain`)* pada model final mengonfirmasi dominasi fitur cuaca akumulatif: **`hari_hujan_30hari` (`57,31%`)**, **`kelembapan_rata2_14hari` (`6,40%`)**, **`suhu_min_rata2_60hari` (`6,33%`)**, **`kelembapan_rata2_30hari` (`5,13%`)**, dan **`suhu_max_rata2_60hari` (`2,90%`)**.

#### 7.2.3 Model 3 (Deep Learning — Tabular ResNet E1)

```text
Model 3 — DengueTabularResNet E1 (1.249 parameter, 38 fitur cuaca):
- Test MAE  : 500,91 kasus (bulanan: 501,88 kasus)
- Test RMSE : 758,86 kasus (bulanan: 758,63 kasus)
- Test R²   : +0,1153 (bulanan: +0,1242)
- Test MAPE : 94,22%
- Pearson r : 0,3804 (harian) | 0,4292 (bulanan)
```

![Prediksi dan Residual Test Set Ketiga Model](reports/figures/fig_18_test_model_predictions.png)

**Contoh Prediksi *Test Set* Model 3 (`Tabular ResNet E1`) — 5 Paling Akurat & 5 Meleset Terbesar:**

| Kategori | `target_ym` | Aktual | Prediksi ResNet | Error (`Aktual - Pred`) | Prediksi XGBoost | Prediksi Naive |
|---|---|---:|---:|---:|---:|---:|
| Akurat #1 | `2024-02` | `767,0` | `729,13` | `+37,87` | `866,54` | `118,0` |
| Akurat #2 | `2024-07` | `712,0` | `560,21` | `+151,79` | `692,66` | `3.164,0` |
| Akurat #3 | `2022-08` | `640,0` | `803,04` | `-163,04` | `938,90` | `1.055,0` |
| Akurat #4 | `2022-11` | `428,0` | `599,06` | `-171,06` | `481,19` | `640,0` |
| Akurat #5 | `2022-10` | `358,0` | `551,08` | `-193,08` | `469,23` | `964,0` |
| Meleset #1 (KLB) | `2024-04` | `3.164,0` | `839,62` | `+2.324,38` | `1.011,69` | `310,0` |
| Meleset #2 (KLB) | `2024-05` | `3.019,0` | `847,22` | `+2.171,78` | `987,94` | `767,0` |
| Meleset #3 (KLB) | `2024-03` | `2.204,0` | `802,84` | `+1.401,16` | `850,26` | `117,0` |
| Meleset #4 | `2023-02` | `434,0` | `905,51` | `-471,51` | `814,56` | `428,0` |
| Meleset #5 | `2023-04` | `499,0` | `954,89` | `-455,89` | `787,53` | `525,0` |

### 7.3 Perbandingan Ketiga Model

| Model | Test MAE | Test RMSE | Test $R^2$ | Test MAPE (%) | Pearson $r$ (Bulanan) | Training Time (detik) | Inference Time (detik) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (Model 1a — Naive `α=1.0`)** | `578,99` | `1.017,11` | `-0,5894` | **`71,49%`** | `0,0602` | `0,0001s` | `0,000183s` |
| **Baseline (Model 1b — Damped `α=0.7`)** | `535,56` | `908,64` | `-0,2685` | `80,87%` | `0,0602` | `0,0001s` | **`0,000056s`** |
| **Baseline (Model 1c — Ridge `α=50.000`)** | `511,03` | `746,37` | `+0,1441` | `103,79%` | `0,5463` | `0,0307s` | `0,004202s` |
| **Advanced (Model 2 — XGBoost Tuned)** | **`480,51`** | **`724,64`** | **`+0,1932`** | `99,71%` | **`0,5834`** | `0,2115s` | `0,012370s` |
| **Deep Learning (Model 3 — Tabular ResNet E1)** | `500,91` | `758,86` | `+0,1153` | `94,22%` | `0,4292` | `4,9053s` | `0,000977s` |

*(Catatan waktu eksekusi: seluruh waktu diukur memakai `time.perf_counter()` pada CPU yang sama untuk 1× pelatihan pada `Train` `3.653` baris dan 1× inferensi batch pada `Test` `762` baris.)*

**Catatan perbandingan:** `Naive` dan `Damped` memakai histori kasus DBD, sedangkan `Ridge`, `XGBoost`, dan `Tabular ResNet` memakai `38` fitur cuaca yang sama. Perbandingan algoritma yang setara adalah `Ridge` vs `XGBoost` vs `Tabular ResNet`, sedangkan `Naive` dan `Damped` berperan sebagai pembanding persistence.

![Perbandingan Metrik Test Set dan Generalization Gap](reports/figures/fig_20_test_comparison_bars.png)

### 7.4 Analisis Hasil

1. **Model Terbaik (Pra-Iterasi):** **XGBoost Tuned (Model 2)** merupakan model terbaik pada *Test Set* dengan **Test MAE `480,51`**, **Test RMSE `724,64`**, **Test $R^2 = +0,1932$** (`+0,2108` bulanan), dan korelasi musiman tertinggi (**Pearson $r = 0,5834$** bulanan). Seluruh tiga model berbasis cuaca (`XGBoost`, `Ridge`, `Tabular ResNet`) berhasil mencatat $R^2$ positif pada *Test Set* pasca-pandemi.
2. **Perbandingan dengan Baseline:** Dibandingkan **Naive Persistence** (`RMSE 1.017,11`, `MAE 578,99`, $R^2 -0,5894$), **XGBoost Tuned** memangkas **Test RMSE sebesar `28,8%`** dan **Test MAE sebesar `17,0%`**, sedangkan **Tabular ResNet E1** memangkas **Test RMSE sebesar `25,4%`** dan **Test MAE sebesar `13,5%`**. Bahkan dibanding **Damped Persistence Tuned** (`RMSE 908,64`), XGBoost unggul **`20,3%`** pada RMSE.
3. **Trade-off:** Model baseline *persistence* hampir instan (`< 0,001s`) namun lumpuh ketika terjadi lonjakan KLB; **XGBoost Tuned** memberikan kompromi terbaik antara akurasi tertinggi, pelatihan cepat (`0,21s`), dan transparansi fitur; sementara **Tabular ResNet E1** memerlukan pelatihan terlama (`4,91s` untuk 18 epoch) namun menghasilkan **inferensi batch paling cepat (`0,00098s`, ~12× lebih cepat dari XGBoost)** di antara model berbasis cuaca serta lebih stabil saat rezim turun di *Validation Set* (`Val MAE 371,30`).
4. **Error Analysis:** Sumber error terbesar berada pada gelombang **KLB Maret–Mei 2024** (`2.204`, `3.164`, dan `3.019` kasus). Model berbasis cuaca mendeteksi tren kenaikan tepat waktu sejak `2024-02` (`ResNet 729,13` vs `Aktual 767,00`), tetapi prediksinya mentok di rentang `800–1.012` kasus karena tidak memiliki konteks besaran kasus yang sedang meledak. Sebaliknya, **Naive Persistence** mengalami *phase lag* 3 bulan paling parah: memprediksi `117` saat aktual `2.204` (`2024-03`) dan memprediksi `3.164` saat kasus sudah turun ke `712` (`2024-07`). Selain itu, pada transisi tahun `2023` (`189–499` kasus), model murni cuaca sedikit *overestimate* (`~700–950`) karena hanya membaca pola hujan normal.
5. **Overfitting/Underfitting & Generalization Gap:**

| Model | Train RMSE | Val RMSE (COVID) | Test RMSE (Post-COVID+KLB) | Train $R^2$ | Val $R^2$ | Test $R^2$ |
|---|---:|---:|---:|---:|---:|---:|
| **Naive Persistence (`α=1.0`)** | `711,39` | `357,55` | `1.017,11` | `-0,3911` | `-0,4102` | `-0,5894` |
| **Damped Persistence (`α=0.7`)** | `611,44` | `327,19` | `908,64` | `-0,0277` | `-0,1809` | `-0,2685` |
| **Ridge Cuaca (`α=50.000`)** | `532,87` | `479,61` | `746,37` | `0,2195` | `-1,5374` | `+0,1441` |
| **XGBoost Tuned** | `464,79` | `487,94` | **`724,64`** | `0,4062` | `-1,6263` | **`+0,1932`** |
| **Tabular ResNet E1** | `544,09` | `434,26` | `758,86` | `0,1863` | `-1,0802` | `+0,1153` |

   Terlihat jelas bahwa `Val R²` negatif pada semua model cuaca bukan akibat *overfitting*, melainkan **pergeseran distribusi era PSBB COVID-19** (`Val mean = 362,84` vs `Train mean = 718,62`); ketika memasuki `Test Set` pasca-pandemi (`mean = 739,38`), seluruh model cuaca kembali menggeneralisasi secara positif ($R^2 = +0,1153$ s.d. $+0,1932$). Sebaliknya, **Tabular ResNet E1** cenderung *mild underfitting* pada puncak tinggi (`Train R² = 0,1863`) karena regularisasi berat dan *early stopping* pada epoch 6 saat validasi era COVID.
6. **Kesesuaian Inductive Bias:** Asumsi *persistence statis* (Bab 6.1.2) terbukti gagal total pada transisi KLB (`r = 0,06`). Asumsi *threshold splits* ortogonal pada **XGBoost** (Bab 6.2.2) terbukti paling sesuai karena curah hujan dan hari hujan memiliki ambang batas biologis nyamuk (`hari_hujan_30hari = 57,31% gain`). *Residual identity prior* **Tabular ResNet** (Bab 6.3.2) efektif menahan *overfitting* pada ~120 bulan latih, namun proyeksi halusnya meratakan lonjakan ekstrem.

### 7.5 Umpan Balik Lifecycle (Iterasi `L -> M -> O`)

Berdasarkan temuan evaluasi `[P]`, dijalankan dua eksperimen umpan balik (`[L]` dan `[L + M]`) yang dilatih murni di `Train` + validasi di `Val` lalu dievaluasi ulang secara transparan pada `Test Set`:

| Temuan dari Evaluasi `[P]` | Tahap yang Diperbaiki | Tindakan | Dampak pada Metrik (Sebelum → Sesudah) |
|---|---|---|---|
| Distribusi target miring tajam (`skewness = 2,022`) membuat prediksi `MSE` tertarik ke rata-rata latih (`718,62`) dan ber-error tinggi di tahun `2020–2023` | `[L]` Transformasi Target (`data`) | Melatih ulang **Tabular ResNet E1** & **XGBoost Tuned** menggunakan target `log1p(target_dengue_m2)` lalu membalikkan lewat `expm1(...)` | **ResNet `log1p`:** `Val MAE` **`371,30 → 272,03`** (`-26,7%`), `Val RMSE` **`434,26 → 318,72`** (mengalahkan Damped `327,19`!), `Test MAE` **`500,91 → 428,90`** (`-14,4%`), `Test MAPE` **`94,22% → 51,76%`** *(trade-off `Test RMSE 758,86 → 795,40` karena konservatif di puncak KLB)*.<br>**XGBoost `log1p`:** `Test MAE` **`480,51 → 410,33`** (`-14,6%`), `Test MAPE` **`99,71% → 55,59%`** *(trade-off `Test RMSE 724,64 → 764,70`)*. |
| Model murni cuaca (`38` fitur) memiliki korelasi musiman baik (`r = 0,58`) namun tidak mengetahui level kasus aktual terkini saat transisi `2023` & awal KLB `2024` | `[L + M]` Fitur Kausal Hibrida (`data + model`) | Menambahkan `1` fitur kasus terakhir terbit (`dengue_prev_known`) menjadi **`39` fitur kausal** pada **XGBoost Tuned** (`raw y` dan `log1p(y)`) | **XGBoost Hybrid 39 (`raw y`):** memperbaiki **semua metrik serempak** — `Val RMSE 487,94 → 463,09`, **`Test MAE 480,51 → 464,76`**, **`Test RMSE 724,64 → 719,86`**, **`Test R² +0,1932 → +0,2039`**, **`Pearson r bulanan 0,5834 → 0,6172`**.<br>**XGBoost Hybrid 39 + `log1p(y)`:** mencetak **`Val MAE 270,08`**, **`Val RMSE 307,18`**, dan **`Test MAE terbaik mutlak 399,48` (`MAPE 47,91%`)** *(trade-off `Test RMSE 785,89`)*. |

![Dampak Iterasi Umpan Balik Lifecycle pada Test Set](reports/figures/fig_21_lifecycle_feedback_iteration.png)

---

## BAB VIII. CONCLUSION

### 8.1 Kesimpulan Utama

- **Model Terbaik:** Pada skema prediktor cuaca kausal (`38` fitur), **XGBoost Tuned (Model 2)** merupakan model terbaik di *Test Set* (`Test MAE = 480,51`, `Test RMSE = 724,64`, `Test R² = +0,1932`, `Pearson r bulanan = 0,5834`), mengungguli **Tabular ResNet E1** (`Test MAE = 500,91`, `Test RMSE = 758,86`, `Test R² = +0,1153`), **Ridge Cuaca Tuned** (`Test RMSE = 746,37`, `Test R² = +0,1441`), **Damped Persistence** (`Test RMSE = 908,64`, `Test R² = -0,2685`), dan **Naive Persistence** (`Test RMSE = 1.017,11`, `Test R² = -0,5894`). Setelah iterasi Umpan Balik Lifecycle (`Bab 7.5`), varian **XGBoost Hybrid `39` fitur (`raw y`)** meningkatkan kinerja lebih lanjut ke **`Test MAE = 464,76`**, **`Test RMSE = 719,86`**, **`Test R² = +0,2039`**, dan **`Pearson r = 0,6172`**.
- **Alasan Keunggulan:** Pemisahan berbasis ambang batas ortogonal pada *tree ensemble* XGBoost mampu menangkap sifat *non-linear* dan ambang biologis perkembangbiakan *Aedes aegypti* (seperti jumlah hari hujan 30 hari `hari_hujan_30hari` yang menyumbang `57,31%` *gain*), sekaligus memprediksi kenaikan risiko tanpa *phase lag* 3 bulan seperti model *persistence*. Sementara itu, **Tabular ResNet E1** menunjukkan ketahanan stabil saat penurunan kasus (`Val MAE = 371,30`) dan waktu inferensi batch tercepat di antara model cuaca (`0,000977s`).
- **Pencapaian Goals (Bab 1.3):**
  1. *Integrasi & fitur lag (`1.3.1`):* **Tercapai** — `5.265` baris harian BMKG + OpenDengue (`5.206` efektif) terolah bersih ke dalam `38` fitur cuaca kausal harian & *rolling* 7–60 hari tanpa kebocoran data.
  2. *Desain & partisi kronologis (`1.3.2`):* **Tercapai** — ketiga paradigma (**Naive/Damped Baseline**, **XGBoost**, dan **Tabular ResNet**) dievaluasi pada partisi blok bulan konsisten (`70,2% / 15,2% / 14,6%`).
  3. *Analisis pengaruh fitur jeda waktu (`1.3.3`):* **Tercapai** — terbukti fitur *rolling* 14–60 hari (`hari_hujan_30hari`, `kelembapan_rata2_14hari`, `suhu_min_rata2_60hari`, `kelembapan_rata2_30hari`) mendominasi keputusan model jauh melebihi cuaca 1 hari mentah.
  4. *Perbandingan metrik objektif (`1.3.4`):* **Tercapai** — seluruh model dibandingkan lengkap memakai MAE, RMSE, $R^2$, MAPE, Pearson $r$, serta waktu *training* dan *inference*.
  5. *Dukungan kewaspadaan dini SDG 3.3 (`1.3.5`):* **Tercapai sebagai alat bantu peringatan arah tren `+2 bulan`**, dengan catatan perlunya kalibrasi level pada kejadian KLB ekstrem.

### 8.2 Key Insights

- **Insight dari Data:**
  1. **Validasi biologis `+2 bulan`:** Puncak curah hujan historis DKI Jakarta terjadi pada **Februari (`522,10 mm`)** dan puncak rata-rata kasus DBD muncul tepat **2 bulan setelahnya pada April (`1.330,43` kasus)** (`fig_02`).
  2. **Akumulasi lebih bermakna dari cuaca sesaat:** Korelasi cuaca 1 hari terhadap target `+2 bulan` lemah (`curah_hujan = 0,177`), tetapi fitur *rolling* 30 hari melonjak (`kelembapan_rata2_30hari = 0,475`; `hari_hujan_30hari = 0,458`) karena nyamuk membutuhkan waktu kumulatif untuk berkembang biak (`fig_04`).
  3. **Pergeseran rezim (*Regime Shift*) pandemi & KLB:** *Validation Set* (`2020–2022`) jatuh saat PSBB/PPKM COVID-19 (`mean = 362,84` kasus/bulan), separuh dari *Train* (`718,62`) dan *Test* (`739,38`), sementara KLB April 2024 melonjak ke `3.164` kasus. Faktor non-cuaca inilah yang membatasi prediksi murni meteorologis.
- **Insight dari Modeling:**
  1. **Pengendalian kapasitas wajib saat target bulanan berulang:** Meskipun input harian berjumlah `3.653` baris, label target unik pada *Train* tetap `120` bulan; tanpa regularisasi ketat (`n_estimators=23, reg_lambda=100` pada XGBoost dan `1.249` parameter + *early stopping* pada Tabular ResNet), model langsung menghafal hari-hari latih (*overfitting*).
  2. **Sinergi cuaca + histori terkini & transformasi distribusi:** Model cuaca unggul membaca arah musiman tanpa keterlambatan fase (`r` hingga `0,57` vs `Naive 0,06`), dan penggabungan `log1p(y)` serta sinyal `dengue_prev_known` (`Bab 7.5`) membuktikan kompromi nyata antara error bulan normal (**Test MAE terbaik `399,48`**) dan deteksi KLB (**Test RMSE terbaik `719,86`**).

### 8.3 Ringkasan per Tahap Lifecycle (`L -> M -> O -> P`)

| Tahap | Keputusan Kunci | Pelajaran Utama |
|---|---|---|
| **L — Learning Problem** | Merumuskan masalah sebagai *fixed-horizon causal tabular regression* (`+2 bulan`), memisahkan partisi berdasarkan blok bulan kronologis, dan merekayasa `38` fitur cuaca harian + *rolling* 7–60 hari tanpa `dengue_lag`. | *Random split* pada data harian berlabel bulanan menyebabkan *100% data leakage*; pemisahan kronologis per bulan menjaga integritas evaluasi meski *Test* belum tersentuh. |
| **M — Model Design** | Menetapkan `Naive Persistence` sebagai tolok ukur persistence berbasis histori kasus, `Ridge` sebagai pembanding linear dengan `38` fitur cuaca, `XGBoost` untuk interaksi ambang non-linear, dan mengganti `LSTM` (*time-series*) menjadi `DengueTabularResNet` (`1.249` parameter) agar model cuaca konsisten tabular kausal. | `Ridge`, `XGBoost`, dan `Tabular ResNet` memakai `38` fitur cuaca yang sama sehingga perbandingan algoritmanya adil (*apple-to-apple*). `Naive` dan `Damped` adalah pembanding persistence yang memakai histori kasus, jadi tidak dibaca sebagai satu ranking algoritma. |
| **O — Optimization** | Melakukan *tuning* `GridSearchCV` / `RandomizedSearchCV` (`PredefinedSplit`) pada Baseline & XGBoost, serta 4 eksperimen optimasi (`E1–E4`) dengan `AdamW`, `Dropout`, `ReduceLROnPlateau`, dan *early stopping* pada Tabular ResNet. | Pada ~120 rezim bulan efektif, model lebih ringkas dengan regularisasi kuat (`XGB depth=5, n=23`; `ResNet d_model=16, 1 blok`) mengalahkan model berkapasitas besar. |
| **P — Predict & Evaluate** | Mengevaluasi seluruh artefak terbekukan **sekali** pada *Test Set* (`2022-07` s.d. `2024-07`) memakai MAE, RMSE, $R^2$, MAPE, Pearson $r$, dan *timing*, lalu menjalankan 1 iterasi umpan balik transparan (`log1p(y)` & *Causal Hybrid `39` fitur*). | Model cuaca bangkit dari $R^2$ negatif di era COVID menjadi $R^2$ positif di *Test Set* (`+0,12` s.d. `+0,20`) dan mengalahkan *Naive*, tetapi puncak KLB `3.164` masih butuh konteks epidemiologis terkini. |

### 8.4 Kontribusi Proyek

- **Manfaat Praktis:** Memberikan prototipe mesin prediktif `+2 bulan` berbasis data cuaca terbuka BMKG yang dapat membantu Dinas Kesehatan DKI Jakarta menjadwalkan intervensi preventif (fogging, Pemberantasan Sarang Nyamuk/PSN, sosialisasi puskesmas, dan kesiapan logistik rumah sakit) lebih awal sebelum puncak kasus terjadi.
- **Kontribusi terhadap SDGs:** Mendukung secara tidak langsung pencapaian **SDG 3 Target 3.3** (*menanggulangi penyakit menular tropis seperti DBD*) melalui penyediaan sistem *decision-support* kuantitatif yang terukur (`Test RMSE` turun `28,8%` dibanding *Naive Baseline*). **Keterbatasan kontribusi:** model ini bersifat prediktif-pendukung, tidak mengukur efektivitas intervensi medis/kebijakan kesehatan, serta tidak mencakup faktor sosial-perilaku (mobilitas, PSN, atau serotipe virus).
- **Pembelajaran yang Didapat:** Pentingnya disiplin *anti-leakage* sejak *data preparation*, keselarasan antara desain fitur dengan asumsi algoritma (*inductive bias*), pembacaan jujur atas *regime shift* pandemi, serta penggunaan *lifecycle feedback loop* berbasis analisis residual nyata.

---

## BAB IX. KETERBATASAN & FUTURE WORK

### 9.1 Keterbatasan Penelitian

1. **Resolusi Target Bulanan vs Input Harian:** Data OpenDengue hanya tersedia secara bulanan sehingga ~30 baris harian per bulan berbagi nilai target identik; hal ini membatasi variasi target independen (`171` bulan total).
2. **Absennya Variabel Non-Meteorologis:** Variabel epidemiologis dan perilaku seperti imunitas populasi pasca-KLB, serotipe dominan (DENV-1 s.d. DENV-4), kepadatan penduduk per kecamatan, mobilitas/PSBB, serta intensitas fogging belum tersedia dalam dataset.
3. **Underprediction pada Puncak KLB Ekstrem:** Karena *loss* `MSE` dan bobot latih didominasi bulan-bulan normal/sedang (`median = 482` kasus), puncak KLB langka seperti April–Mei 2024 (`3.019–3.164` kasus) masih diestimasi terlalu rendah (`~840–1.091`).

### 9.2 Rencana Pengembangan (*Future Work*)

1. **Data Surveilans Mingguan & Spasial Per Wilayah:** Mengintegrasikan laporan kasus mingguan per kota/kabupaten administratif DKI Jakarta serta variabel non-cuaca (indeks mobilitas, angka bebas jentik/ABJ, dan riwayat serotipe).
2. **Adopsi Model Hibrida & *Asymmetric Loss*:** Mengembangkan jalur produksi berbasis **Causal Hybrid (`39` fitur)** serta menguji *Quantile Loss* atau *Sample-Weighted MSE* agar penalti deteksi telat pada bulan KLB (`> 1.500` kasus) lebih diprioritaskan.
3. **Ensemble Lintas Paradigma & *Rolling Retraining*:** Menggabungkan prediksi **XGBoost** dan **Tabular ResNet** (*stacking/blending*) disertai skema *sliding retraining* berkala tiap bulan agar bobot model beradaptasi terus terhadap pergeseran iklim dan rezim pasca-pandemi.

---

## BAB X. REPRODUCIBILITY, STRUKTUR REPOSITORI & CHECKLIST GITHUB

| Komponen Finalisasi GitHub | Status | Verifikasi di Repositori |
|---|---|---|
| **Seluruh notebook berisi output eksekusi** | Terpenuhi | Notebook `01` s.d. `06` tersimpan lengkap beserta *stdout*, tabel HTML, dan `21` grafik tersemat. |
| **`requirements.txt` rapi & kompatibel** | Terpenuhi | Memuat seluruh dependensi dengan batas versi minimal kompatibel (`numpy>=1.26.0`, `pandas>=2.2.0`, `scikit-learn>=1.5.0`, `xgboost>=2.0.0`, `torch>=2.0.0`, dll.). |
| **README informatif lengkap (Bab I–X)** | Terpenuhi | Merangkum latar belakang, formulasi, EDA, data preparation, desain/tuning 3 model, evaluasi Test Set, iterasi umpan balik, kesimpulan, dan *future work*. |
| **Struktur folder terorganisasi** | Terpenuhi | Terpisah rapi ke `notebooks/`, `src/`, `models/`, `reports/figures/`, dan `data/` lokal. |
| **`.gitignore` mengecualikan file data/cache** | Terpenuhi | Mengecualikan folder `data/`, `.venv/`/`venv/`, `__pycache__/`, `.ipynb_checkpoints/`, `.vscode/`, dan file metadata OS. |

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
│   ├── 03_model_design_advanced_ml.ipynb # [M] Model 2 - Advanced XGBoost (Bab 6.2)
│   ├── 04_tuning_baseline_ml.ipynb       # [O] Tuning Varian Baseline Hold-out Val (Bab 6.1.6)
│   ├── 04_tuning_advanced_ml.ipynb       # [O] Tuning & Overfitting Control XGBoost (Bab 6.2.4-6.2.5)
│   ├── 04_deep_learning_design.ipynb     # [M+O] Model 3 - Tabular ResNet, training awal (Bab 6.3)
│   ├── 05_deep_learning_optimization.ipynb # [O] Optimasi & diagnosis Model 3 (Bab 6.3.4-6.3.7)
│   └── 06_evaluation_test.ipynb          # [P] Evaluasi Final Test Set & Umpan Balik Lifecycle (Bab 7)
├── src/
│   └── build_dataset.py       # Skrip integrasi & unduh fallback dataset
├── models/
│   ├── .gitkeep
│   ├── baseline_model.pkl              # Artefak model baseline terlatih (Bab 6.1)
│   ├── baseline_damped_tuned.json      # Konfigurasi JSON baseline damped tuned
│   ├── baseline_ridge_tuned.pkl        # Artefak model Ridge linear baseline tuned
│   ├── resnet_model.pt                 # Checkpoint Tabular ResNet awal (Bab 6.3.5)
│   ├── resnet_best.pt                  # Checkpoint Tabular ResNet terbaik hasil optimasi (Bab 6.3.6)
│   ├── xgboost_best.pkl                # Artefak model XGBoost validasi Bab 6.2
│   ├── xgboost_best.json               # Konfigurasi JSON model XGBoost Bab 6.2
│   ├── xgboost_tuned.pkl               # Artefak model XGBoost optimal Minggu 4 (Bab 6.2.4)
│   └── xgboost_tuned.json              # Konfigurasi JSON model XGBoost optimal Minggu 4
├── reports/
│   ├── figures/               # Grafik PNG hasil eksekusi notebook (fig_01 - fig_21)
│   ├── resnet_model_summary.txt # Ringkasan arsitektur Tabular ResNet awal
│   ├── resnet_best_model_summary.txt # Ringkasan arsitektur model terbaik
│   ├── resnet_val_evaluation.json # Metrik evaluasi awal Tabular ResNet
│   ├── resnet_optimization_results.json # Hasil empat eksperimen optimasi
│   └── test_evaluation_results.json # Hasil evaluasi Test Set & iterasi Bab 7
├── demo/
│   ├── demo_lib.py            # Logika prediksi dan skenario what-if
│   ├── demo_samples.csv       # 762 baris test untuk demo (203 KB)
│   └── build_demo_data.py     # Skrip pembuat sampel demo
├── app.py                     # Aplikasi Streamlit Model 2 XGBoost Tuned
├── .gitignore
├── requirements.txt
└── README.md
```

### Demo Online (Streamlit)

Demo menyajikan Model 2 XGBoost Tuned, model terbaik pada Test Set menurut Bab 7.4 dan Bab 8.1.

Tautan demo: https://dbd-xgboost-kelompok8.streamlit.app/

1. Jalankan dari root proyek:
   ```bash
   streamlit run app.py
   ```
2. Isi demo:
   - **Prediksi Historis:** pilih bulan target, lihat prediksi, aktual, selisih, dan grafik 25 bulan.
   - **Simulasi What-If:** ubah hari hujan, curah hujan, kelembapan, dan suhu minimum, lalu lihat perubahan prediksi.
   - **Input Data Baru (2026):** masukkan tanggal observasi dan parameter cuaca harian BMKG (parameter yang tidak tersedia dapat dinonaktifkan untuk memakai rata-rata historis bulan kalender yang sama).
   - **Perbandingan Model:** tabel metrik lima model pada Test Set.
   - **Feature Importance:** 12 fitur dengan gain tertinggi.
3. Data demo diambil dari `data/processed/test.csv` dan disimpan sebagai `demo/demo_samples.csv` agar aplikasi bisa berjalan tanpa folder `data/` yang di-ignore Git. Untuk membangun ulang sampel, jalankan `python demo/build_demo_data.py`.
4. Deploy ke Streamlit Community Cloud memakai repository ini, branch `main`, dan file `app.py`. Setiap push ke `main` memicu deploy ulang otomatis.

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
   - `notebooks/04_tuning_baseline_ml.ipynb`
   - `notebooks/04_tuning_advanced_ml.ipynb`
   - `notebooks/04_deep_learning_design.ipynb`
   - `notebooks/05_deep_learning_optimization.ipynb`
   - `notebooks/06_evaluation_test.ipynb`

---

## DAFTAR PUSTAKA

Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting deep learning models for tabular data. *Advances in Neural Information Processing Systems (NeurIPS)*, 34, 18932-18943.

Ichwani, A. S., & Wibawa, H. A. (2019). Prediksi angka kejadian Demam Berdarah Dengue (DBD) berdasarkan faktor cuaca menggunakan metode Extreme Learning Machine (Studi kasus Kecamatan Tembalang). *Jurnal IPTEK*, 23(1), 31-34. https://doi.org/10.31284/j.iptek.2019.v23i1.471

Syahbani, A. N., & Sukendra, D. M. (2020). Peramalan jumlah kasus Demam Berdarah Dengue berdasarkan surveilans kasus dan curah hujan. *HIGEIA Journal of Public Health Research and Development*, 4(1), 84-95. https://doi.org/10.15294/higeia.v4i1/33686

Tarmana, D. (2014). Potensi peluang Demam Berdarah Dengue (DBD) berdasarkan proyeksi perubahan iklim (Studi kasus: DKI Jakarta). *The Indonesian Journal of Infectious Disease*, 1(1), 12-19.

