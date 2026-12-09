"""Demo online Model 2 (XGBoost Tuned) untuk prediksi kasus DBD +2 bulan.

Jalankan dari root proyek:
    streamlit run app.py
"""

from datetime import date
from pathlib import Path
import hashlib
import json

import altair as alt
import pandas as pd
import streamlit as st

from demo import demo_lib

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"

st.set_page_config(
    page_title="Demo Prediksi DBD +2 Bulan",
    page_icon=":material/health_and_safety:",
    layout="wide",
)


ST_WIDTH_KW = (
    {"width": "stretch"}
    if tuple(int(p) for p in st.__version__.split(".")[:2]) >= (1, 50)
    else {"use_container_width": True}
)


def num(value: float, digits: int = 0) -> str:
    text = f"{value:,.{digits}f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


def grouped_bar(
    frame: pd.DataFrame,
    x_field: str,
    series_field: str,
    value_field: str,
    x_title: str,
    colors: list[str],
    height: int = 360,
    label_angle: int = -45,
    x_order: list[str] | None = None,
) -> alt.Chart:
    return (
        alt.Chart(frame)
        .mark_bar()
        .encode(
            x=alt.X(
                f"{x_field}:N",
                title=x_title,
                axis=alt.Axis(labelAngle=label_angle),
                sort=x_order,
            ),
            xOffset=f"{series_field}:N",
            y=alt.Y(f"{value_field}:Q", title="Kasus"),
            color=alt.Color(
                f"{series_field}:N",
                title=None,
                scale=alt.Scale(range=colors),
            ),
            tooltip=[x_field, series_field, value_field],
        )
        .properties(height=height)
    )


def file_sig(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


@st.cache_resource
def get_model(version: str):
    return demo_lib.load_model()


@st.cache_data
def get_samples(version: str) -> pd.DataFrame:
    return demo_lib.load_samples()


@st.cache_data
def get_json(name: str, version: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


model = get_model(file_sig(demo_lib.MODEL_PATH))
features = demo_lib.model_features(model)
samples = get_samples(file_sig(demo_lib.SAMPLES_PATH))
monthly = demo_lib.monthly_table(samples, model, features)
test_data = get_json("test_evaluation_results.json", file_sig(REPORTS / "test_evaluation_results.json"))
tuning_data = get_json("xgboost_tuning_evaluation.json", file_sig(REPORTS / "xgboost_tuning_evaluation.json"))

st.title("Prediksi Kasus DBD DKI Jakarta, 2 Bulan ke Depan")
st.caption(
    "Demo Model 2 XGBoost Tuned. Model memakai 38 fitur cuaca harian dan rolling 7 sampai 60 hari. "
    "Test set dipakai sekali untuk evaluasi akhir, bukan untuk melatih ulang."
)

with st.sidebar:
    st.subheader("Model")
    st.markdown(
        "- **XGBoost Tuned**\n"
        "- Test MAE **480,51** kasus\n"
        "- Test RMSE **724,64** kasus\n"
        "- Test R2 **+0,1932**\n"
        "- 38 fitur cuaca kausal\n"
        "- Horizon **+2 bulan**"
    )
    st.divider()
    st.caption(
        "Demo memakai 762 baris harian dari periode test (Mei 2022 sampai Mei 2024) "
        "dengan label target Juli 2022 sampai Juli 2024."
    )
    st.link_button(
        "Repository GitHub",
        "https://github.com/AchmadAlvin/dataScience_kelompok_8",
        **ST_WIDTH_KW,
    )

tab_history, tab_whatif, tab_custom, tab_compare, tab_importance, tab_about = st.tabs(
    ["Prediksi Historis", "Simulasi What-If", "Input Data Baru (2026)", "Perbandingan Model", "Feature Importance", "Tentang"]
)

with tab_history:
    st.subheader("Prediksi pada bulan target")
    months = monthly["target_ym"].tolist()
    selected = st.selectbox("Pilih bulan target", months, index=len(months) - 1)
    row = monthly.loc[monthly["target_ym"] == selected].iloc[0]

    col1, col2, col3 = st.columns(3)
    col1.metric("Prediksi XGBoost", num(row["Prediksi"]))
    col2.metric("Aktual", num(row["Aktual"]))
    col3.metric("Selisih absolut", num(row["Selisih absolut"]))

    long_history = monthly.melt(
        id_vars="target_ym",
        value_vars=["Aktual", "Prediksi"],
        var_name="Seri",
        value_name="Kasus",
    )
    st.altair_chart(
        grouped_bar(
            long_history,
            "target_ym",
            "Seri",
            "Kasus",
            "Bulan target",
            colors=["#4C78A8", "#E45756"],
        ),
        **ST_WIDTH_KW,
    )
    st.caption(
        "Prediksi bulanan adalah rata-rata prediksi harian pada bulan target. "
        "Aktual adalah rata-rata label bulan tersebut."
    )

    with st.expander("Tabel lengkap 25 bulan target"):
        table = monthly.copy()
        table["Aktual"] = table["Aktual"].round(0)
        table["Prediksi"] = table["Prediksi"].round(0)
        table["Selisih absolut"] = table["Selisih absolut"].round(0)
        st.dataframe(table, hide_index=True, **ST_WIDTH_KW)

with tab_whatif:
    st.subheader("Simulasi skenario cuaca")
    st.write(
        "Pilih bulan dasar, lalu ubah empat indikator cuaca utama. "
        "Perubahan disebar proporsional ke fitur rolling 7, 14, 30, dan 60 hari. "
        "Prediksi dasar dihitung dengan slider pada nilai aslinya."
    )

    month_base = st.selectbox("Bulan dasar", months, index=len(months) - 1, key="whatif_month")
    month_df = demo_lib.month_frame(samples, month_base)
    raw_base = demo_lib.base_params(month_df)
    base = {
        "rain_days_30": float(int(round(raw_base["rain_days_30"]))),
        "rain_30": float(int(round(raw_base["rain_30"] / 10.0)) * 10),
        "rh_14": float(int(round(raw_base["rh_14"]))),
        "tn_60": float(round(raw_base["tn_60"], 1)),
    }

    col1, col2 = st.columns(2)
    rain_days = col1.slider(
        "Hari hujan 30 hari terakhir",
        min_value=0,
        max_value=30,
        value=int(base["rain_days_30"]),
        step=1,
        key=f"rain_days_{month_base}",
    )
    rain_30 = col1.slider(
        "Curah hujan 30 hari (mm)",
        min_value=0,
        max_value=800,
        value=int(base["rain_30"]),
        step=10,
        key=f"rain_30_{month_base}",
    )
    rh_14 = col2.slider(
        "Kelembapan rata-rata 14 hari (%)",
        min_value=50,
        max_value=100,
        value=int(base["rh_14"]),
        step=1,
        key=f"rh_14_{month_base}",
    )
    tn_60 = col2.slider(
        "Suhu minimum rata-rata 60 hari (C)",
        min_value=20.0,
        max_value=30.0,
        value=float(base["tn_60"]),
        step=0.1,
        key=f"tn_60_{month_base}",
    )

    params = {
        "rain_days_30": float(rain_days),
        "rain_30": float(rain_30),
        "rh_14": float(rh_14),
        "tn_60": float(tn_60),
    }

    base_pred = demo_lib.scenario_prediction(month_df, model, features, base, base)
    scenario_pred = demo_lib.scenario_prediction(month_df, model, features, params, base)
    delta = scenario_pred - base_pred

    col1, col2, col3 = st.columns(3)
    col1.metric("Prediksi dasar", num(base_pred))
    col2.metric("Prediksi skenario", num(scenario_pred))
    col3.metric("Perubahan", f"{num(delta)} kasus")

    compare = pd.DataFrame(
        {
            "Kategori": ["Prediksi dasar", "Prediksi skenario"],
            "Kasus": [base_pred, scenario_pred],
        }
    )
    scenario_chart = (
        alt.Chart(compare)
        .mark_bar(size=70)
        .encode(
            x=alt.X("Kategori:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Kasus:Q", title="Kasus"),
            color=alt.Color(
                "Kategori:N",
                title=None,
                scale=alt.Scale(range=["#4C78A8", "#59A14F"]),
                legend=None,
            ),
            tooltip=["Kategori", alt.Tooltip("Kasus:Q", format=".0f")],
        )
        .properties(height=280, width=440)
    )
    st.altair_chart(scenario_chart)

    st.caption(
        "Skenario ini menyederhanakan kondisi cuaca. Model berbasis pohon memakai ambang batas, "
        "sehingga perubahan slider yang kecil bisa belum mengubah prediksi. Hasilnya bukan ramalan "
        "resmi dan belum memperhitungkan faktor non-cuaca seperti mobilitas, program PSN, atau serotipe virus."
    )

with tab_custom:
    st.subheader("Prediksi dari Input Cuaca Harian Baru (Contoh: 2026)")
    st.write(
        "Pilih tanggal observasi (misal **2026-09-01** → memprediksi bulan **2026-11**), "
        "lalu isi parameter cuaca yang Anda temukan. **Jika ada parameter yang tidak tersedia di sumber data Anda** "
        "(misalnya tidak ada `suhu_min`, `suhu_max`, `lama_penyinaran`, atau `angin_max`), **hapus centangnya** "
        "agar kolom dinonaktifkan dan otomatis memakai rata-rata historis Jakarta pada bulan kalender yang sama."
    )

    c_date, c_freq = st.columns([1, 2])
    obs_date = c_date.date_input(
        "Tanggal input cuaca",
        value=date(2026, 9, 1),
        min_value=date(2010, 1, 1),
        max_value=date(2030, 12, 31),
        key="custom_obs_date",
    )
    hist_defaults = demo_lib.month_historical_defaults(samples, obs_date.month)

    rain_freq_map = {
        "Tidak Pernah (0 hari/minggu)": 0.0,
        "Kering / Jarang (1 hari/minggu)": 1.0,
        "Transisi (2 hari/minggu)": 2.0,
        "Sedang (3 hari/minggu)": 3.0,
        "Cukup Sering (4 hari/minggu)": 4.0,
        "Musim Hujan (5 hari/minggu)": 5.0,
        "Ekstrem (6 hari/minggu)": 6.0,
        "Tiap Hari (7 hari/minggu)": 7.0,
    }
    rain_freq_label = c_freq.select_slider(
        "Perkiraan frekuensi hujan 1–2 bulan terakhir",
        options=list(rain_freq_map.keys()),
        value="Kering / Jarang (1 hari/minggu)",
        key="custom_rain_freq",
    )
    rain_days_week = rain_freq_map[rain_freq_label]

    def optional_number(container, label: str, key: str, default_val: float, fallback_val: float, min_v: float, max_v: float, step_v: float = 0.1, enabled_default: bool = True) -> tuple[float, bool]:
        use_it = container.checkbox(f"Isi {label}", value=enabled_default, key=f"use_{key}")
        val = container.number_input(
            label if use_it else f"{label} (otomatis historis bln {obs_date.month}: {fallback_val:.2f})",
            min_value=min_v,
            max_value=max_v,
            value=round(default_val if use_it else fallback_val, 2),
            step=step_v,
            format="%.2f",
            disabled=not use_it,
            key=f"val_{key}",
        )
        return (float(val) if use_it else float(fallback_val)), use_it

    col_left, col_right = st.columns(2)
    in_suhu_min, used_smin = optional_number(col_left, "Suhu minimum harian (°C)", "suhu_min", hist_defaults["suhu_min"], hist_defaults["suhu_min"], 15.0, 35.0, 0.01, enabled_default=False)
    in_suhu_max, used_smax = optional_number(col_left, "Suhu maksimum harian (°C)", "suhu_max", hist_defaults["suhu_max"], hist_defaults["suhu_max"], 20.0, 42.0, 0.01, enabled_default=False)
    in_suhu_rata2, used_savg = optional_number(col_left, "Suhu rata-rata harian (°C)", "suhu_rata2", 31.66, hist_defaults["suhu_rata2"], 18.0, 40.0, 0.01, enabled_default=True)
    in_kelembapan, used_hum = optional_number(col_left, "Kelembapan udara rata-rata (%)", "kelembapan", 59.01, hist_defaults["kelembapan"], 20.0, 100.0, 0.01, enabled_default=True)

    in_curah_hujan, used_rain = optional_number(col_right, "Curah hujan harian (mm)", "curah_hujan", 0.0, hist_defaults["curah_hujan"], 0.0, 300.0, 0.01, enabled_default=True)
    in_penyinaran, used_sun = optional_number(col_right, "Lama penyinaran matahari (jam/hari)", "penyinaran", hist_defaults["lama_penyinaran"], hist_defaults["lama_penyinaran"], 0.0, 12.0, 0.01, enabled_default=False)
    in_angin_max, used_wmax = optional_number(col_right, "Kecepatan angin maksimum (m/s)", "angin_max", hist_defaults["angin_max"], hist_defaults["angin_max"], 0.0, 30.0, 0.01, enabled_default=False)
    in_angin_rata2, used_wavg = optional_number(col_right, "Kecepatan angin rata-rata (m/s)", "angin_rata2", 0.86, hist_defaults["angin_rata2"], 0.0, 20.0, 0.01, enabled_default=True)

    custom_row = demo_lib.build_row_from_daily_bmkg(
        obs_date=obs_date,
        suhu_min=in_suhu_min,
        suhu_max=in_suhu_max,
        suhu_rata2=in_suhu_rata2,
        kelembapan=in_kelembapan,
        curah_hujan=in_curah_hujan,
        lama_penyinaran=in_penyinaran,
        angin_max=in_angin_max,
        angin_rata2=in_angin_rata2,
        rain_days_per_week=rain_days_week,
    )
    custom_pred = float(demo_lib.predict_rows(model, custom_row, features)[0])
    target_ym_str = demo_lib.target_month_plus2(obs_date)

    used_count = sum([used_smin, used_smax, used_savg, used_hum, used_rain, used_sun, used_wmax, used_wavg])
    m1, m2, m3 = st.columns(3)
    m1.metric("Bulan Input Cuaca", obs_date.strftime("%Y-%m"))
    m2.metric("Bulan Target (+2 Bulan)", target_ym_str)
    m3.metric("Prediksi Kasus DBD", f"{num(custom_pred)} kasus", help=f"Menggunakan {used_count}/8 parameter manual + {8-used_count} nilai historis bulan {obs_date.month}")

    ref_df = pd.DataFrame(
        {
            "Acuan": [
                "Rata-rata COVID (Val)",
                "Rata-rata Train (Normal)",
                "Rata-rata Test (2022-2024)",
                f"Prediksi {target_ym_str}",
            ],
            "Kasus": [363.0, 719.0, 739.0, custom_pred],
        }
    )
    ref_chart = (
        alt.Chart(ref_df)
        .mark_bar(size=55)
        .encode(
            x=alt.X("Acuan:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Kasus:Q", title="Jumlah Kasus Bulanan"),
            color=alt.Color(
                "Acuan:N",
                scale=alt.Scale(range=["#9E9E9E", "#4C78A8", "#72B7B2", "#E45756"]),
                legend=None,
            ),
            tooltip=["Acuan", alt.Tooltip("Kasus:Q", format=".0f")],
        )
        .properties(height=280)
    )
    st.altair_chart(ref_chart, **ST_WIDTH_KW)

    with st.expander("Lihat 38 fitur hasil konversi otomatis yang masuk ke XGBoost"):
        preview_feats = pd.DataFrame(
            {"Fitur": features, "Nilai": [round(float(custom_row[f].iloc[0]), 4) for f in features]}
        )
        st.dataframe(preview_feats, hide_index=True, **ST_WIDTH_KW, height=360)

    st.caption(
        "Catatan: parameter yang dinonaktifkan otomatis diisi rata-rata historis Jakarta untuk bulan kalender yang sama. "
        "Nilai rolling 7–60 hari diasumsikan sepola dengan kombinasi parameter aktif & historis tersebut."
    )

with tab_compare:
    st.subheader("Perbandingan model pada test set")
    comp = pd.DataFrame(test_data["test_comparison"])
    short_names = {
        "Naive Persistence (Baseline 6.1)": "Naive",
        "Damped Persistence (Tuned a=0.7)": "Damped",
        "Ridge Cuaca (Tuned a=50000)": "Ridge",
        "XGBoost Tuned (Model 2)": "XGBoost",
        "Tabular ResNet E1 (Model 3)": "ResNet",
    }
    comp["Label"] = comp["Model"].map(short_names).fillna(comp["Model"])

    table_cols = [
        "Label",
        "Test MAE",
        "Test RMSE",
        "Test R2",
        "Test MAPE (%)",
        "Test Pearson r (Bulanan)",
    ]
    table = comp[table_cols].rename(
        columns={
            "Label": "Model",
            "Test Pearson r (Bulanan)": "r Bulanan",
        }
    )
    st.table(
        table.style.format(
            {
                "Test MAE": "{:.2f}",
                "Test RMSE": "{:.2f}",
                "Test R2": "{:.4f}",
                "Test MAPE (%)": "{:.2f}",
                "r Bulanan": "{:.4f}",
            }
        )
    )

    order = comp.sort_values("Test MAE")["Label"].tolist()
    long_compare = comp.melt(
        id_vars="Label",
        value_vars=["Test MAE", "Test RMSE"],
        var_name="Metrik",
        value_name="Kasus",
    )
    st.altair_chart(
        grouped_bar(
            long_compare,
            "Label",
            "Metrik",
            "Kasus",
            "Model",
            colors=["#4C78A8", "#F58518"],
            label_angle=0,
            x_order=order,
        ),
        **ST_WIDTH_KW,
    )
    st.caption(
        "XGBoost Tuned punya MAE dan RMSE terendah di antara model pada skema 38 fitur cuaca. "
        "Naive Persistence tetap unggul di validation, tetapi kalah jauh pada test set pasca-pandemi."
    )

with tab_importance:
    st.subheader("Fitur paling berpengaruh")
    importance = demo_lib.gain_importance(model, features)
    top = importance.head(12)
    importance_chart = (
        alt.Chart(top)
        .mark_bar(color="#8C6BB1")
        .encode(
            y=alt.Y("Fitur:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
            x=alt.X("Gain (%):Q", title="Kontribusi gain (%)"),
            tooltip=["Fitur", alt.Tooltip("Gain (%):Q", format=".2f")],
        )
        .properties(height=380)
    )
    st.altair_chart(importance_chart, **ST_WIDTH_KW)
    table_imp = top.copy()
    table_imp["Gain"] = table_imp["Gain"].round(0).astype("int64")
    table_imp["Gain (%)"] = table_imp["Gain (%)"].round(2)
    st.dataframe(table_imp, hide_index=True, **ST_WIDTH_KW, height=440)
    st.caption(
        "Nilai gain dihitung langsung dari model yang dipakai demo. "
        "hari_hujan_30hari, kelembapan_rata2_14hari, dan suhu_min_rata2_60hari adalah fitur paling dominan."
    )

with tab_about:
    st.subheader("Tentang model")
    best = tuning_data["randomized_search"]["best_params"]
    config_lines = "\n".join(f"- `{key}`: {value}" for key, value in best.items())
    st.markdown(
        f"""
**Algoritma.** XGBoost Regressor dengan 38 fitur cuaca kausal dan horizon target +2 bulan.

**Konfigurasi terpilih (RandomizedSearchCV).**

{config_lines}

**Metrik test.**

| Metrik | Nilai |
|---|---:|
| MAE | 480,51 |
| RMSE | 724,64 |
| R2 | +0,1932 |
| MAPE | 99,71% |
| Pearson r bulanan | 0,5834 |

**Keterbatasan.**
1. Model hanya membaca cuaca, tanpa data kasus terkini, mobilitas, atau intervensi kesehatan.
2. Lonjakan KLB ekstrem 2024 masih sulit diikuti karena prediksi mentok di kisaran 850 sampai 1.012 kasus.
3. Demo ini menampilkan performa pada periode test yang sudah dievaluasi, bukan sistem peringatan dini real-time.
4. Iterasi umpan balik di Bab 7.5 (log1p dan fitur hibrida 39) tidak dipakai di demo ini karena model tersebut tidak disimpan sebagai artefak final.
        """
    )
