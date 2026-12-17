import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="Estimasi US AQI Bandung - 15622",
    layout="wide"
)

FITUR = [
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
]
TARGET = "us_aqi"

@st.cache_data
def load_and_prepare_data(csv_path="air_quality_historical.csv"):
    df = pd.read_csv(csv_path)
    raw_rows = len(df)
    for col in FITUR + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df_clean = df.dropna(subset=FITUR + [TARGET, "date"]).drop_duplicates().copy()
    df_clean = df_clean.sort_values("date").reset_index(drop=True)
    split_idx = int(len(df_clean) * 0.8)
    train_df = df_clean.iloc[:split_idx].copy()
    test_df = df_clean.iloc[split_idx:].copy()
    return df, df_clean, train_df, test_df, raw_rows

@st.cache_resource
def load_models(X_train, y_train):
    dt_loaded = None
    rf_loaded = None
    try:
        dt_loaded = joblib.load("dt_model_15622.joblib")
    except Exception:
        dt_loaded = None
    try:
        rf_loaded = joblib.load("rf_model_15622.joblib")
    except Exception:
        rf_loaded = None

    if dt_loaded is None:
        dt_loaded = DecisionTreeRegressor(
            max_depth=5, min_samples_split=2, min_samples_leaf=1, random_state=42
        )
        dt_loaded.fit(X_train, y_train)

    if rf_loaded is None:
        rf_loaded = RandomForestRegressor(
            n_estimators=100, max_depth=5, min_samples_split=2, min_samples_leaf=1, random_state=42
        )
        rf_loaded.fit(X_train, y_train)

    return dt_loaded, rf_loaded

def hitung_metrik(nama, model, X, y_true):
    pred = model.predict(X)
    mae = mean_absolute_error(y_true, pred)
    mse = mean_squared_error(y_true, pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, pred)
    return {
        "Model": nama,
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
    }

def kategori_aqi(nilai):
    if nilai <= 50:
        return "Baik (Good)"
    elif nilai <= 100:
        return "Sedang (Moderate)"
    elif nilai <= 150:
        return "Tidak Sehat bagi Kelompok Sensitif"
    elif nilai <= 200:
        return "Tidak Sehat (Unhealthy)"
    elif nilai <= 300:
        return "Sangat Tidak Sehat (Very Unhealthy)"
    else:
        return "Berbahaya (Hazardous)"

st.title("Estimasi Nilai US AQI Kota Bandung — 15622")
st.caption("Neisya Dyah Kartika (A11.2024.15622) | Decision Tree Regression & Random Forest Regression")

try:
    _, df_clean, train_df, test_df, raw_rows = load_and_prepare_data()
except FileNotFoundError:
    st.error("File 'air_quality_historical.csv' tidak ditemukan di folder proyek. Pastikan file CSV ada sejajar dengan app.py.")
    st.stop()

X_train, y_train = train_df[FITUR], train_df[TARGET]
X_test, y_test = test_df[FITUR], test_df[TARGET]
dt_model, rf_model = load_models(X_train, y_train)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Data & Persiapan",
    "2. Modeling & Evaluasi",
    "3. Transparansi AI",
    "4. Simulasi Estimasi",
])

with tab1:
    st.subheader("Data Understanding & Persiapan Data")
    st.write(
        "Dataset bersumber dari Zenodo (Air Quality Dataset for Bandung, Open-Meteo Air Quality API / CAMS Global) "
        "dengan target estimasi us_aqi dan 6 fitur polutan (pm2_5, pm10, carbon_monoxide, nitrogen_dioxide, sulphur_dioxide, ozone). "
        "Data dibersihkan dari nilai kosong/duplikat, dipastikan tipe datanya sesuai, diurutkan berdasarkan tanggal, lalu dibagi 80:20 secara kronologis."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baris Awal", f"{raw_rows}")
    c2.metric("Baris Bersih", f"{len(df_clean)}")
    c3.metric("Data Latih (80%)", f"{len(train_df)}")
    c4.metric("Data Uji (20%)", f"{len(test_df)}")

    st.write(
        f"Rentang tanggal data bersih: **{df_clean['date'].min().date()}** s.d. **{df_clean['date'].max().date()}**."
    )
    st.dataframe(df_clean[["date"] + FITUR + [TARGET]].head(10), use_container_width=True)

with tab2:
    st.subheader("Proses Modeling & Pengujian pada Data Uji")
    st.write(
        "Kedua model regresi dilatih pada data latih yang sama (Decision Tree Regression dengan max_depth=5 dan Random Forest Regression dengan n_estimators=100, max_depth=5, random_state=42), "
        "lalu diuji pada data uji menggunakan metrik MAE, MSE, RMSE, dan R2."
    )
    df_eval = pd.DataFrame([
        hitung_metrik("Decision Tree Regression", dt_model, X_test, y_test),
        hitung_metrik("Random Forest Regression", rf_model, X_test, y_test),
    ])
    st.dataframe(df_eval, use_container_width=True)

    fig_err, ax_err = plt.subplots(figsize=(7, 3.5))
    x_idx = np.arange(len(df_eval))
    width = 0.25
    ax_err.bar(x_idx - width, df_eval["MAE"], width, label="MAE")
    ax_err.bar(x_idx, df_eval["RMSE"], width, label="RMSE")
    ax_err.bar(x_idx + width, df_eval["R2"] * 10, width, label="R2 x 10 (skala visual)")
    ax_err.set_xticks(x_idx)
    ax_err.set_xticklabels(df_eval["Model"])
    ax_err.set_title("Perbandingan Metrik Evaluasi Model — 15622")
    ax_err.legend()
    plt.tight_layout()
    st.pyplot(fig_err)

with tab3:
    st.subheader("Transparansi Cara Kerja AI")
    st.write(
        "Untuk memahami bagaimana model bekerja dan tidak sekadar menjadi kotak hitam, bagian ini menampilkan "
        "tingkat pengaruh tiap fitur polutan (feature importance) serta perbandingan nilai aktual vs prediksi pada data uji."
    )
    fi_df = pd.DataFrame({
        "Fitur": FITUR,
        "Decision Tree": dt_model.feature_importances_,
        "Random Forest": rf_model.feature_importances_,
    }).sort_values("Random Forest", ascending=False)

    col_fi1, col_fi2 = st.columns([1, 1.4])
    with col_fi1:
        st.dataframe(fi_df.round(4), use_container_width=True)
    with col_fi2:
        fig_fi, ax_fi = plt.subplots(figsize=(6.5, 3.5))
        ax_fi.barh(fi_df["Fitur"][::-1], fi_df["Random Forest"][::-1], color="#2b6cb0")
        ax_fi.set_xlabel("Feature Importance (Random Forest)")
        ax_fi.set_title("Pengaruh Fitur Polutan terhadap US AQI")
        plt.tight_layout()
        st.pyplot(fig_fi)

    model_grafik = st.selectbox(
        "Pilih model untuk melihat grafik Aktual vs Prediksi:",
        ["Random Forest Regression", "Decision Tree Regression"]
    )
    model_pilihan = rf_model if model_grafik == "Random Forest Regression" else dt_model
    pred_uji = model_pilihan.predict(X_test)

    fig_pred, ax_pred = plt.subplots(figsize=(9, 3.6))
    ax_pred.plot(test_df["date"], y_test.values, label="Aktual US AQI", color="#1a202c", linewidth=1.5)
    ax_pred.plot(test_df["date"], pred_uji, label=f"Prediksi ({model_grafik})", color="#e53e3e", linestyle="--", linewidth=1.5)
    ax_pred.set_xlabel("Tanggal")
    ax_pred.set_ylabel("US AQI")
    ax_pred.set_title(f"Aktual vs Prediksi US AQI ({model_grafik}) — 15622")
    ax_pred.legend()
    plt.tight_layout()
    st.pyplot(fig_pred)

with tab4:
    st.subheader("Simulasi Estimasi Nilai US AQI")
    st.write("Masukkan nilai konsentrasi 6 polutan untuk melihat estimasi US AQI pada waktu pengamatan yang sama.")

    col_in1, col_in2 = st.columns(2)
    with col_in1:
        pm2_5 = st.number_input("pm2_5", min_value=0.0, value=float(round(X_test["pm2_5"].median(), 2)), step=0.5)
        pm10 = st.number_input("pm10", min_value=0.0, value=float(round(X_test["pm10"].median(), 2)), step=0.5)
        co = st.number_input("carbon_monoxide", min_value=0.0, value=float(round(X_test["carbon_monoxide"].median(), 2)), step=5.0)
    with col_in2:
        no2 = st.number_input("nitrogen_dioxide", min_value=0.0, value=float(round(X_test["nitrogen_dioxide"].median(), 2)), step=0.5)
        so2 = st.number_input("sulphur_dioxide", min_value=0.0, value=float(round(X_test["sulphur_dioxide"].median(), 2)), step=0.5)
        o3 = st.number_input("ozone", min_value=0.0, value=float(round(X_test["ozone"].median(), 2)), step=0.5)

    if st.button("Hitung Estimasi US AQI"):
        input_data = pd.DataFrame([{
            "pm2_5": pm2_5,
            "pm10": pm10,
            "carbon_monoxide": co,
            "nitrogen_dioxide": no2,
            "sulphur_dioxide": so2,
            "ozone": o3,
        }])[FITUR]

        pred_dt = float(dt_model.predict(input_data)[0])
        pred_rf = float(rf_model.predict(input_data)[0])

        res1, res2 = st.columns(2)
        res1.metric("Decision Tree Regression", f"{pred_dt:.2f}", kategori_aqi(pred_dt))
        res2.metric("Random Forest Regression", f"{pred_rf:.2f}", kategori_aqi(pred_rf))

st.markdown("---")
st.caption(
    "Catatan keterbatasan: Estimasi didasarkan pada data pemodelan atmosfer (Open-Meteo / CAMS Global) untuk Kota Bandung "
    "dan memperkirakan nilai US AQI pada waktu yang sama, bukan peramalan hari ke depan."
)
