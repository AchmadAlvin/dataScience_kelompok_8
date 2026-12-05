"""
Utilitas akuisisi dan integrasi dataset harian cuaca BMKG & kasus DBD bulanan (+2 bulan)
DKI Jakarta (2010-2024).

Prioritas pencarian sumber raw dataset:
1. Lokal di `project/data/raw/`
2. Lokal di `../dataset/raw/` (folder kerja utama)
3. Unduh otomatis via `kagglehub` & GitHub OpenDengue (berguna saat dijalankan di Colab
   setelah clone repositori yang tidak meng-upload folder `data/`).
"""
from __future__ import annotations

import glob
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

OPENDENGUE_URL = (
    "https://github.com/OpenDengue/master-repo/"
    "raw/main/data/releases/V1.3.1/Temporal_extract_V1_3_1.zip"
)


def get_project_root() -> Path:
    """Mengembalikan path root folder `project/`."""
    return Path(__file__).resolve().parent.parent


def ensure_raw_datasets(raw_dir: Path | None = None, allow_download: bool = True) -> dict[str, Path]:
    """
    Memastikan ketiga file raw dataset tersedia di `data/raw/`.
    Menyalin dari `../dataset/raw/` bila tersedia secara lokal, atau mengunduh dari sumber asli.
    """
    project_root = get_project_root()
    if raw_dir is None:
        raw_dir = project_root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    fallback_raw_dir = project_root.parent / "dataset" / "raw"
    expected_files = {
        "climate": raw_dir / "climate_data.csv",
        "dengue_weather_2021_2024": raw_dir / "jakarta-dengue-weather_2021-2024.csv",
        "opendengue": raw_dir / "dengue_dki_jakarta_bulanan_2004_2024.csv",
    }

    # 1. Salin dari ../dataset/raw/ bila belum ada di project/data/raw/
    for target_path in expected_files.values():
        if not target_path.exists() and fallback_raw_dir.exists():
            candidate = fallback_raw_dir / target_path.name
            if candidate.exists():
                shutil.copy2(candidate, target_path)

    missing = [k for k, p in expected_files.items() if not p.exists()]
    if missing and not allow_download:
        raise FileNotFoundError(
            f"Raw dataset belum lengkap di {raw_dir}: {missing}. "
            "Aktifkan allow_download=True atau salin manual ke data/raw/."
        )

    if missing and allow_download:
        import kagglehub
        import requests

        if not expected_files["climate"].exists():
            clim_dl = Path(kagglehub.dataset_download("greegtitan/indonesia-climate"))
            matches = [
                Path(p)
                for p in glob.glob(str(clim_dl / "**" / "*.csv"), recursive=True)
                if "climate_data" in Path(p).name.lower()
            ]
            if not matches:
                raise FileNotFoundError("climate_data.csv tidak ditemukan dari unduhan Kaggle.")
            shutil.copy2(matches[0], expected_files["climate"])

        if not expected_files["dengue_weather_2021_2024"].exists():
            dw_dl = Path(kagglehub.dataset_download("yutakatarokusumah/jakarta-dengue-weather-2021-2024"))
            matches = [
                Path(p)
                for p in glob.glob(str(dw_dl / "**" / "*.csv"), recursive=True)
                if "jakarta-dengue-weather" in Path(p).name.lower()
            ]
            if not matches:
                raise FileNotFoundError("jakarta-dengue-weather_2021-2024.csv tidak ditemukan dari unduhan Kaggle.")
            shutil.copy2(matches[0], expected_files["dengue_weather_2021-2024"])

        if not expected_files["opendengue"].exists():
            zip_path = raw_dir / "opendengue.zip"
            resp = requests.get(OPENDENGUE_URL, timeout=180)
            resp.raise_for_status()
            zip_path.write_bytes(resp.content)
            with zipfile.ZipFile(zip_path, "r") as zf:
                csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
                selected = next((n for n in csv_names if "temporal" in Path(n).name.lower()), csv_names[0])
                with zf.open(selected) as f:
                    od_raw = pd.read_csv(f, low_memory=False)
            od = od_raw[
                (od_raw["ISO_A0"] == "IDN")
                & (od_raw["adm_1_name"].str.upper() == "DKI JAKARTA")
                & (od_raw["T_res"] == "Month")
            ].copy()
            od["calendar_start_date"] = pd.to_datetime(od["calendar_start_date"], errors="coerce")
            od = od[
                (od["calendar_start_date"] >= "2004-01-01")
                & (od["calendar_start_date"] <= "2024-07-31")
            ].copy()
            od.to_csv(expected_files["opendengue"], index=False)

    return expected_files


def _load_clean_daily_station_weather(raw_paths: dict[str, Path]) -> pd.DataFrame:
    """Memuat & membersihkan observasi cuaca harian BMKG dari dua stasiun referensi DKI Jakarta."""
    num_cols = [
        "suhu_min",
        "suhu_max",
        "suhu_rata2",
        "kelembapan",
        "curah_hujan",
        "lama_penyinaran",
        "angin_max",
        "angin_rata2",
    ]
    clim_rename = {
        "Tn": "suhu_min",
        "Tx": "suhu_max",
        "Tavg": "suhu_rata2",
        "RH_avg": "kelembapan",
        "RR": "curah_hujan",
        "ss": "lama_penyinaran",
        "ff_x": "angin_max",
        "ff_avg": "angin_rata2",
    }
    orig_rename = {
        "TN": "suhu_min",
        "TX": "suhu_max",
        "TAVG": "suhu_rata2",
        "RH_AVG": "kelembapan",
        "RR": "curah_hujan",
        "SS": "lama_penyinaran",
        "FF_X": "angin_max",
        "FF_AVG": "angin_rata2",
    }

    # 1. BMKG 2010-2020 (Stasiun 96741 Tanjung Priok, 96745 Kemayoran)
    clim = pd.read_csv(raw_paths["climate"]).rename(columns=clim_rename)
    c_jkt = clim[clim["station_id"].isin([96741, 96745])].copy()
    c_jkt["date_dt"] = pd.to_datetime(c_jkt["date"], format="%d-%m-%Y", errors="coerce")
    for col in num_cols:
        c_jkt[col] = pd.to_numeric(c_jkt[col], errors="coerce")
        c_jkt.loc[(c_jkt[col] >= 8888) | (c_jkt[col] < 0), col] = np.nan

    # 2. BMKG 2021-2024 (jak-pus = Kemayoran 96745, jak-ut = Tanjung Priok 96741)
    orig = pd.read_csv(raw_paths["dengue_weather_2021_2024"]).rename(columns=orig_rename)
    orig["date_dt"] = pd.to_datetime(orig["DATE"], format="%d-%m-%Y", errors="coerce")
    orig["station_id"] = orig["REG"].map({"jak-pus": 96745, "jak-ut": 96741})
    for col in num_cols:
        orig[col] = pd.to_numeric(orig[col], errors="coerce")
        orig.loc[(orig[col] >= 8888) | (orig[col] < 0), col] = np.nan

    combined = pd.concat(
        [
            c_jkt[["date_dt", "station_id"] + num_cols],
            orig[["date_dt", "station_id"] + num_cols],
        ],
        ignore_index=True,
    )
    return combined[(combined["date_dt"] >= "2010-01-01") & (combined["date_dt"] <= "2024-07-31")].copy()


def build_daily_dataset(
    raw_dir: Path | None = None,
    out_path: Path | None = None,
    allow_download: bool = True,
) -> pd.DataFrame:
    """
    Mengintegrasikan cuaca harian BMKG Jakarta (Stasiun 96745 Kemayoran & 96741 Tanjung Priok)
    periode 2010-01-01 s.d. 2024-05-31 dengan target jumlah kasus DBD bulanan OpenDengue
    DKI Jakarta pada 2 bulan ke depan (target 2010-03 s.d. 2024-07).
    """
    project_root = get_project_root()
    raw_paths = ensure_raw_datasets(raw_dir=raw_dir, allow_download=allow_download)

    if out_path is None:
        out_path = project_root / "data" / "merged" / "dki_jakarta_dengue_weather_2010_2024_daily.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    daily_station = _load_clean_daily_station_weather(raw_paths)
    weather_cols = [
        "suhu_min",
        "suhu_max",
        "suhu_rata2",
        "kelembapan",
        "curah_hujan",
        "lama_penyinaran",
        "angin_max",
        "angin_rata2",
    ]
    daily_avg = daily_station.groupby("date_dt")[weather_cols].mean().sort_index()

    # Reindex kalender harian penuh 2010-01-01 s.d. 2024-05-31 agar berurutan tanpa celah tanggal
    cal_idx = pd.date_range("2010-01-01", "2024-05-31", freq="D")
    df_final = daily_avg.reindex(cal_idx).copy()
    df_final.index.name = "date_dt"
    df_final = df_final.reset_index()

    ym_period = df_final["date_dt"].dt.to_period("M")
    df_final["date"] = df_final["date_dt"].dt.strftime("%Y-%m-%d")
    df_final["ym"] = ym_period.astype(str)
    df_final["year"] = df_final["date_dt"].dt.year
    df_final["month"] = df_final["date_dt"].dt.month
    df_final["day"] = df_final["date_dt"].dt.day
    df_final["day_of_year"] = df_final["date_dt"].dt.dayofyear

    # Muat OpenDengue DKI Jakarta bulanan (tersedia 2004-01 s.d. 2024-07)
    dengue = pd.read_csv(raw_paths["opendengue"])
    dengue["ym_p"] = pd.to_datetime(dengue["calendar_start_date"]).dt.to_period("M")
    dengue_map = dengue.set_index("ym_p")["dengue_total"].to_dict()

    df_final["dengue_current_month"] = ym_period.map(dengue_map)
    df_final["dengue_prev_known"] = (ym_period - 1).map(dengue_map)
    df_final["target_ym"] = (ym_period + 2).astype(str)
    df_final["target_dengue_m2"] = (ym_period + 2).map(dengue_map)

    cols = [
        "date",
        "ym",
        "year",
        "month",
        "day",
        "day_of_year",
        "suhu_min",
        "suhu_max",
        "suhu_rata2",
        "kelembapan",
        "curah_hujan",
        "lama_penyinaran",
        "angin_max",
        "angin_rata2",
        "dengue_current_month",
        "dengue_prev_known",
        "target_ym",
        "target_dengue_m2",
    ]
    df_final = df_final[cols]
    df_final.to_csv(out_path, index=False, float_format="%.4f")
    return df_final


def build_monthly_dataset(
    raw_dir: Path | None = None,
    out_path: Path | None = None,
    allow_download: bool = True,
) -> pd.DataFrame:
    """
    Utilitas opsional untuk agregasi bulanan penuh (2010-01 s.d. 2024-07, 175 baris x 15 kolom)
    sebagai referensi pembanding eksplorasi musiman.
    """
    project_root = get_project_root()
    raw_paths = ensure_raw_datasets(raw_dir=raw_dir, allow_download=allow_download)

    if out_path is None:
        out_path = project_root / "data" / "merged" / "dki_jakarta_dengue_weather_2010_2024_monthly.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    daily_weather = _load_clean_daily_station_weather(raw_paths)
    daily_weather["ym"] = daily_weather["date_dt"].dt.to_period("M")
    daily_weather["days_in_month"] = daily_weather["date_dt"].dt.days_in_month

    st_monthly = (
        daily_weather.groupby(["ym", "station_id"])
        .agg(
            suhu_min=("suhu_min", "mean"),
            suhu_max=("suhu_max", "mean"),
            suhu_rata2=("suhu_rata2", "mean"),
            kelembapan=("kelembapan", "mean"),
            rata2_curah_hujan=("curah_hujan", "mean"),
            days=("days_in_month", "first"),
            lama_penyinaran=("lama_penyinaran", "mean"),
            angin_max=("angin_max", "max"),
            angin_rata2=("angin_rata2", "mean"),
            hari_hujan=("curah_hujan", lambda x: (x > 0).sum()),
        )
        .reset_index()
    )
    st_monthly["total_curah_hujan"] = st_monthly["rata2_curah_hujan"] * st_monthly["days"]

    w_monthly = st_monthly.groupby("ym").agg(
        suhu_min=("suhu_min", "mean"),
        suhu_max=("suhu_max", "mean"),
        suhu_rata2=("suhu_rata2", "mean"),
        kelembapan=("kelembapan", "mean"),
        total_curah_hujan=("total_curah_hujan", "mean"),
        rata2_curah_hujan=("rata2_curah_hujan", "mean"),
        hari_hujan=("hari_hujan", "mean"),
        lama_penyinaran=("lama_penyinaran", "mean"),
        angin_max=("angin_max", "mean"),
        angin_rata2=("angin_rata2", "mean"),
    )

    dengue = pd.read_csv(raw_paths["opendengue"])
    dengue["ym"] = pd.to_datetime(dengue["calendar_start_date"]).dt.to_period("M")

    idx = pd.period_range("2010-01", "2024-07", freq="M")
    df_final = pd.DataFrame(index=idx)
    df_final.index.name = "ym"
    df_final = df_final.join(dengue.set_index("ym")[["dengue_total"]]).join(w_monthly)
    df_final = df_final.reset_index()
    df_final["date"] = df_final["ym"].dt.to_timestamp().dt.strftime("%Y-%m-%d")
    df_final["year"] = df_final["ym"].dt.year
    df_final["month"] = df_final["ym"].dt.month
    df_final["ym"] = df_final["ym"].astype(str)

    cols = [
        "ym",
        "date",
        "year",
        "month",
        "suhu_min",
        "suhu_max",
        "suhu_rata2",
        "kelembapan",
        "total_curah_hujan",
        "rata2_curah_hujan",
        "hari_hujan",
        "lama_penyinaran",
        "angin_max",
        "angin_rata2",
        "dengue_total",
    ]
    df_final = df_final[cols]
    df_final.to_csv(out_path, index=False, float_format="%.4f")
    return df_final


if __name__ == "__main__":
    df_daily = build_daily_dataset(allow_download=False)
    print(f"Dataset harian terintegrasi siap: {df_daily.shape[0]} baris x {df_daily.shape[1]} kolom")
