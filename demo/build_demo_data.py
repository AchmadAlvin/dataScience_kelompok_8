"""Build the small demo sample used by the Streamlit app.

Source: data/processed/test.csv (local only, ignored by Git).
Output: demo/demo_samples.csv (committed, 762 daily rows from the test period).

Run from the project root:
    python demo/build_demo_data.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "processed" / "test.csv"
OUTPUT = ROOT / "demo" / "demo_samples.csv"

FEATURE_COLS = [
    "Tn", "Tx", "Tavg", "RH_avg", "RR", "ss", "ff_x", "ff_avg",
    "Tavg_roll7_mean", "RH_avg_roll7_mean", "RR_roll7_sum", "rain_days_roll7",
    "ss_roll7_mean", "ff_avg_roll7_mean",
    "Tavg_roll14_mean", "RH_avg_roll14_mean", "RR_roll14_sum", "rain_days_roll14",
    "ss_roll14_mean", "ff_avg_roll14_mean",
    "Tn_roll30_mean", "Tx_roll30_mean", "Tavg_roll30_mean", "RH_avg_roll30_mean",
    "RR_roll30_sum", "rain_days_roll30", "ss_roll30_mean", "ff_avg_roll30_mean",
    "Tn_roll60_mean", "Tx_roll60_mean", "Tavg_roll60_mean", "RH_avg_roll60_mean",
    "RR_roll60_sum", "rain_days_roll60", "ss_roll60_mean", "ff_avg_roll60_mean",
    "month_sin", "month_cos",
]


def main() -> None:
    df = pd.read_csv(SOURCE, parse_dates=["date"])
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom fitur tidak ditemukan: {missing}")

    keep = ["date", "ym", "target_ym", *FEATURE_COLS, "target_dengue_m2"]
    out = df[keep].copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    for col in FEATURE_COLS + ["target_dengue_m2"]:
        out[col] = out[col].round(4)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT, index=False)
    print(f"rows={len(out)} cols={len(out.columns)} size={OUTPUT.stat().st_size / 1024:.0f} KB")
    print(f"saved={OUTPUT.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
