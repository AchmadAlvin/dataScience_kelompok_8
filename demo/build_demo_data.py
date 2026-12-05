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
    "suhu_min", "suhu_max", "suhu_rata2", "kelembapan", "curah_hujan", "lama_penyinaran", "angin_max", "angin_rata2",
    "suhu_rata2_7hari", "kelembapan_rata2_7hari", "total_hujan_7hari", "hari_hujan_7hari",
    "penyinaran_rata2_7hari", "angin_rata2_7hari",
    "suhu_rata2_14hari", "kelembapan_rata2_14hari", "total_hujan_14hari", "hari_hujan_14hari",
    "penyinaran_rata2_14hari", "angin_rata2_14hari",
    "suhu_min_rata2_30hari", "suhu_max_rata2_30hari", "suhu_rata2_30hari", "kelembapan_rata2_30hari",
    "total_hujan_30hari", "hari_hujan_30hari", "penyinaran_rata2_30hari", "angin_rata2_30hari",
    "suhu_min_rata2_60hari", "suhu_max_rata2_60hari", "suhu_rata2_60hari", "kelembapan_rata2_60hari",
    "total_hujan_60hari", "hari_hujan_60hari", "penyinaran_rata2_60hari", "angin_rata2_60hari",
    "bulan_sin", "bulan_cos",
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
