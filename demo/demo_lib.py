"""Core logic for the Streamlit demo of the XGBoost Tuned model."""

from pathlib import Path
from datetime import date

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "xgboost_tuned.json"
SAMPLES_PATH = ROOT / "demo" / "demo_samples.csv"

RAIN_DAY_WINDOWS = (7, 14, 30, 60)


def load_model(path: Path = MODEL_PATH) -> xgb.XGBRegressor:
    model = xgb.XGBRegressor()
    model.load_model(str(path))
    return model


def model_features(model: xgb.XGBRegressor) -> list[str]:
    return list(model.get_booster().feature_names)


def load_samples(path: Path = SAMPLES_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values(["target_ym", "date"]).reset_index(drop=True)


def month_options(samples: pd.DataFrame) -> list[str]:
    return sorted(samples["target_ym"].unique().tolist())


def month_frame(samples: pd.DataFrame, target_ym: str) -> pd.DataFrame:
    return samples.loc[samples["target_ym"] == target_ym].copy()


def predict_rows(model: xgb.XGBRegressor, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    return model.predict(frame[features])


def monthly_table(
    samples: pd.DataFrame,
    model: xgb.XGBRegressor,
    features: list[str],
) -> pd.DataFrame:
    frames = []
    for target_ym, frame in samples.groupby("target_ym", sort=True):
        pred = predict_rows(model, frame, features)
        frames.append(
            {
                "target_ym": target_ym,
                "Aktual": float(frame["target_dengue_m2"].mean()),
                "Prediksi": float(np.mean(pred)),
            }
        )
    table = pd.DataFrame(frames)
    table["Selisih absolut"] = (table["Prediksi"] - table["Aktual"]).abs()
    return table


def base_params(month_df: pd.DataFrame) -> dict[str, float]:
    """Nilai awal slider, diambil dari rata-rata bulan terpilih."""
    return {
        "rain_days_30": float(month_df["hari_hujan_30hari"].mean()),
        "rain_30": float(month_df["total_hujan_30hari"].mean()),
        "rh_14": float(month_df["kelembapan_rata2_14hari"].mean()),
        "tn_60": float(month_df["suhu_min_rata2_60hari"].mean()),
    }


def apply_scenario(month_df: pd.DataFrame, params: dict[str, float], base: dict[str, float]) -> pd.DataFrame:
    """Sebar perubahan slider ke fitur mentah dan fitur rolling terkait.

    Slider mewakili nilai 30 hari (hari hujan, curah hujan) dan nilai rata-rata
    14 atau 60 hari. Perubahan disebar proporsional ke jendela 7, 14, 30, 60 hari
    agar hubungan antarfitur tetap masuk akal. Jika slider tidak diubah, hasilnya
    sama persis dengan data asli.
    """
    out = month_df.copy()

    delta_days = params["rain_days_30"] - base["rain_days_30"]
    delta_rain = params["rain_30"] - base["rain_30"]
    delta_rh = params["rh_14"] - base["rh_14"]
    delta_tn = params["tn_60"] - base["tn_60"]

    for window in RAIN_DAY_WINDOWS:
        col = f"hari_hujan_{window}hari"
        out[col] = (out[col] + delta_days * window / 30.0).clip(0, window)

        col = f"total_hujan_{window}hari"
        out[col] = (out[col] + delta_rain * window / 30.0).clip(lower=0)

    out["curah_hujan"] = (out["curah_hujan"] + delta_rain / 30.0).clip(lower=0)

    out["kelembapan"] = (out["kelembapan"] + delta_rh).clip(0, 100)
    for window in (7, 14, 30, 60):
        col = f"kelembapan_rata2_{window}hari"
        out[col] = (out[col] + delta_rh).clip(0, 100)

    out["suhu_min"] = out["suhu_min"] + delta_tn
    out["suhu_max"] = out["suhu_max"] + delta_tn
    out["suhu_rata2"] = out["suhu_rata2"] + delta_tn
    for window in (30, 60):
        out[f"suhu_min_rata2_{window}hari"] = out[f"suhu_min_rata2_{window}hari"] + delta_tn
        out[f"suhu_max_rata2_{window}hari"] = out[f"suhu_max_rata2_{window}hari"] + delta_tn
    for window in (7, 14, 30, 60):
        out[f"suhu_rata2_{window}hari"] = out[f"suhu_rata2_{window}hari"] + delta_tn

    return out


def scenario_prediction(
    month_df: pd.DataFrame,
    model: xgb.XGBRegressor,
    features: list[str],
    params: dict[str, float],
    base: dict[str, float],
) -> float:
    scenario = apply_scenario(month_df, params, base)
    return float(np.mean(predict_rows(model, scenario, features)))


def gain_importance(model: xgb.XGBRegressor, features: list[str]) -> pd.DataFrame:
    scores = model.get_booster().get_score(importance_type="gain")
    rows = [{"Fitur": f, "Gain": float(scores.get(f, 0.0))} for f in features]
    table = pd.DataFrame(rows).sort_values("Gain", ascending=False).reset_index(drop=True)
    total = table["Gain"].sum()
    table["Gain (%)"] = 0.0 if total == 0 else table["Gain"] / total * 100.0
    return table


def target_month_plus2(obs_date: date | pd.Timestamp | str) -> str:
    """Mengembalikan bulan target (+2 bulan) dari tanggal observasi cuaca."""
    period = pd.Timestamp(obs_date).to_period("M") + 2
    return str(period)


def month_historical_defaults(samples: pd.DataFrame, month: int) -> dict[str, float]:
    """Mengembalikan rata-rata historis Jakarta pada bulan kalender tertentu."""
    sub = samples.loc[samples["date"].dt.month == int(month)]
    if sub.empty:
        sub = samples
    cols = [
        "suhu_min",
        "suhu_max",
        "suhu_rata2",
        "kelembapan",
        "curah_hujan",
        "lama_penyinaran",
        "angin_max",
        "angin_rata2",
    ]
    defaults = {c: float(sub[c].mean()) for c in cols}
    defaults["rain_days_per_week"] = float(round(sub["hari_hujan_7hari"].mean()))
    return defaults


def build_row_from_daily_bmkg(
    obs_date: date | pd.Timestamp | str,
    suhu_min: float,
    suhu_max: float,
    suhu_rata2: float,
    kelembapan: float,
    curah_hujan: float,
    lama_penyinaran: float,
    angin_max: float,
    angin_rata2: float,
    rain_days_per_week: float,
) -> pd.DataFrame:
    """Bangun 1 baris lengkap berisi 38 fitur dari input cuaca harian BMKG."""
    ts = pd.Timestamp(obs_date)
    month = ts.month
    bulan_sin = float(np.sin(2.0 * np.pi * month / 12.0))
    bulan_cos = float(np.cos(2.0 * np.pi * month / 12.0))

    avg_rain_intensity = float(curah_hujan) if curah_hujan > 0 else (10.0 if rain_days_per_week > 0 else 0.0)

    row: dict[str, float] = {
        "suhu_min": float(suhu_min),
        "suhu_max": float(suhu_max),
        "suhu_rata2": float(suhu_rata2),
        "kelembapan": float(kelembapan),
        "curah_hujan": float(curah_hujan),
        "lama_penyinaran": float(lama_penyinaran),
        "angin_max": float(angin_max),
        "angin_rata2": float(angin_rata2),
        "bulan_sin": bulan_sin,
        "bulan_cos": bulan_cos,
    }

    for window in RAIN_DAY_WINDOWS:
        est_rain_days = float(np.clip(round(rain_days_per_week * (window / 7.0)), 0, window))
        if curah_hujan > 0 and est_rain_days == 0:
            est_rain_days = 1.0
        est_rain_sum = float(curah_hujan + max(0.0, est_rain_days - (1.0 if curah_hujan > 0 else 0.0)) * avg_rain_intensity)
        if est_rain_days == 0:
            est_rain_sum = 0.0

        row[f"suhu_rata2_{window}hari"] = float(suhu_rata2)
        row[f"kelembapan_rata2_{window}hari"] = float(kelembapan)
        row[f"total_hujan_{window}hari"] = est_rain_sum
        row[f"hari_hujan_{window}hari"] = est_rain_days
        row[f"penyinaran_rata2_{window}hari"] = float(lama_penyinaran)
        row[f"angin_rata2_{window}hari"] = float(angin_rata2)

        if window in (30, 60):
            row[f"suhu_min_rata2_{window}hari"] = float(suhu_min)
            row[f"suhu_max_rata2_{window}hari"] = float(suhu_max)

    return pd.DataFrame([row])
