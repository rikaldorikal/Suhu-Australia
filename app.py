import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

st.set_page_config(
    page_title="Eksplorasi & Clustering Suhu Australia",
    page_icon="🌡️",
    layout="wide"
)

sns.set_theme(style="whitegrid")

st.title("🌡️ Eksplorasi Dataset Australian Average Maximum Temperature")
st.markdown(
    "**Mata Kuliah:** Pemrograman Sistem Cerdas | "
    "**Metode:** Exploratory Data Analysis (EDA) & K-Means Clustering"
)

# Sidebar untuk upload data & pengaturan
st.sidebar.header("⚙️ Pengaturan Data")
uploaded_file = st.sidebar.file_uploader(
    "Upload file CSV (AustralianAverageMaxTemp.csv)",
    type=["csv"]
)

default_path = "AustralianAverageMaxTemp.csv"
df = None

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.sidebar.success("Dataset berhasil dimuat dari file upload.")
elif os.path.exists(default_path):
    df = pd.read_csv(default_path)
    st.sidebar.info(f"Dataset dimuat otomatis dari `{default_path}`.")
else:
    st.warning(
        "File `AustralianAverageMaxTemp.csv` belum ditemukan. "
        "Silakan upload file CSV melalui sidebar di sebelah kiri, atau letakkan file tersebut di folder yang sama dengan `app.py`."
    )
    st.stop()

# 1. Struktur Dataset
st.header("1. Struktur Dataset")
col1, col2 = st.columns(2)
col1.metric("Jumlah Baris", df.shape[0])
col2.metric("Jumlah Kolom", df.shape[1])

st.subheader("5 Baris Pertama Data")
st.dataframe(df.head(), use_container_width=True)

# 2. Kualitas Data
st.header("2. Pemeriksaan Kualitas Data")
quality = pd.DataFrame({
    "Tipe Data": df.dtypes.astype(str),
    "Missing Value": df.isna().sum(),
    "Persentase Missing (%)": (df.isna().mean() * 100).round(2),
    "Jumlah Nilai Unik": df.nunique(dropna=True)
})
st.dataframe(quality, use_container_width=True)
st.write(f"**Jumlah baris duplikat:** {df.duplicated().sum()}")

missing_counts = df.isna().sum()
missing_counts = missing_counts[missing_counts > 0].sort_values(ascending=False)
if len(missing_counts) > 0:
    fig, ax = plt.subplots(figsize=(10, 4))
    missing_counts.plot(kind="bar", ax=ax, color="#4c72b0")
    ax.set_title("Jumlah Missing Value per Kolom")
    ax.set_xlabel("Kolom")
    ax.set_ylabel("Jumlah Nilai Kosong")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    st.pyplot(fig)
else:
    st.success("Tidak ditemukan missing value pada dataset.")

# 3. Statistik Deskriptif
st.header("3. Statistik Deskriptif")
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
if numeric_cols:
    st.dataframe(df[numeric_cols].describe().T, use_container_width=True)
else:
    st.warning("Tidak ada kolom numerik yang terdeteksi.")
    st.stop()

# 4. Distribusi & Boxplot
st.header("4. Distribusi & Kemungkinan Outlier")
cols_to_plot = numeric_cols[:12]

tab1, tab2, tab3 = st.tabs(["Histogram Distribusi", "Boxplot Outlier", "Heatmap Korelasi"])

with tab1:
    ncols = 2
    nrows = int(np.ceil(len(cols_to_plot) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4 * nrows))
    axes = np.array(axes).reshape(-1)
    for ax, col in zip(axes, cols_to_plot):
        sns.histplot(df[col].dropna(), kde=True, ax=ax)
        ax.set_title(f"Distribusi {col}")
    for ax in axes[len(cols_to_plot):]:
        ax.remove()
    plt.tight_layout()
    st.pyplot(fig)

with tab2:
    fig, ax = plt.subplots(figsize=(max(10, len(cols_to_plot) * 1.1), 5))
    sns.boxplot(data=df[cols_to_plot], ax=ax)
    ax.set_title("Boxplot Variabel Numerik")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    st.pyplot(fig)

with tab3:
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr()
        fig, ax = plt.subplots(figsize=(min(14, max(8, len(numeric_cols))), 6))
        sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
        ax.set_title("Heatmap Korelasi Variabel Numerik")
        plt.tight_layout()
        st.pyplot(fig)
    else:
        st.info("Korelasi memerlukan minimal dua kolom numerik.")

# 5. Pemeriksaan Kolom Geografis
lower_to_original = {str(c).strip().lower(): c for c in df.columns}
lat_col = next((lower_to_original[k] for k in ["latitude", "lat"] if k in lower_to_original), None)
lon_col = next((lower_to_original[k] for k in ["longitude", "lon", "long", "lng"] if k in lower_to_original), None)

if lat_col is not None and lon_col is not None:
    st.header("5. Persebaran Geografis")
    geo = df[[lat_col, lon_col]].apply(pd.to_numeric, errors="coerce").dropna()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(geo[lon_col], geo[lat_col], s=15, alpha=0.6)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Persebaran Titik Data Geografis")
    plt.tight_layout()
    st.pyplot(fig)

# 6. K-Means Clustering
st.header("6. K-Means Clustering")
cluster_features = [
    c for c in numeric_cols
    if c not in [lat_col, lon_col] and df[c].nunique(dropna=True) > 1
]

if len(cluster_features) < 2:
    st.warning("Fitur numerik bervariasi kurang dari dua untuk dilakukan clustering.")
    st.stop()

cluster_data = df[cluster_features].apply(pd.to_numeric, errors="coerce").dropna()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(cluster_data)

if X_scaled.shape[0] >= 4:
    max_k = min(10, X_scaled.shape[0] - 1)
    k_values = list(range(2, max_k + 1))
    inertia_values = []
    silhouette_results = []

    for k in k_values:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X_scaled)
        inertia_values.append(model.inertia_)
        if 1 < len(np.unique(labels)) < len(labels):
            silhouette_results.append((k, silhouette_score(X_scaled, labels)))

    silhouette_table = pd.DataFrame(silhouette_results, columns=["K", "Silhouette Score"])

    col_elbow, col_sil = st.columns(2)
    with col_elbow:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(k_values, inertia_values, marker="o")
        ax.set_xlabel("Jumlah Cluster (K)")
        ax.set_ylabel("Inertia")
        ax.set_title("Elbow Method")
        ax.set_xticks(k_values)
        plt.tight_layout()
        st.pyplot(fig)

    with col_sil:
        if not silhouette_table.empty:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(silhouette_table["K"], silhouette_table["Silhouette Score"], marker="o", color="green")
            ax.set_xlabel("Jumlah Cluster (K)")
            ax.set_ylabel("Silhouette Score")
            ax.set_title("Evaluasi Silhouette Score")
            ax.set_xticks(k_values)
            plt.tight_layout()
            st.pyplot(fig)

    best_k = int(silhouette_table.loc[silhouette_table["Silhouette Score"].idxmax(), "K"])
    selected_k = st.sidebar.slider("Jumlah Cluster (K)", min_value=2, max_value=max_k, value=best_k)

    kmeans_final = KMeans(n_clusters=selected_k, random_state=42, n_init=10)
    labels = kmeans_final.fit_predict(X_scaled)

    cluster_result = cluster_data.copy()
    cluster_result["Cluster"] = labels

    st.subheader(f"Hasil Clustering (K = {selected_k})")
    cluster_counts = cluster_result["Cluster"].value_counts().sort_index()
    cluster_profile = cluster_result.groupby("Cluster")[cluster_features].mean().round(3)

    col_c1, col_c2 = st.columns([1, 2])
    with col_c1:
        st.write("**Jumlah Anggota per Cluster**")
        st.dataframe(cluster_counts.to_frame("Jumlah Data"), use_container_width=True)
    with col_c2:
        st.write("**Rata-rata Fitur per Cluster (Profil)**")
        st.dataframe(cluster_profile, use_container_width=True)

    # Visualisasi 2D
    variances = cluster_data[cluster_features].var().sort_values(ascending=False)
    x_feature, y_feature = variances.index[:2]
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.scatterplot(
        data=cluster_result,
        x=x_feature,
        y=y_feature,
        hue="Cluster",
        palette="viridis",
        alpha=0.75,
        s=40,
        ax=ax
    )
    ax.set_title(f"Visualisasi Cluster 2D: {x_feature} vs {y_feature}")
    plt.tight_layout()
    st.pyplot(fig)

    # Peta Cluster jika ada koordinat
    if lat_col is not None and lon_col is not None:
        location_result = df.loc[cluster_result.index, [lat_col, lon_col]].copy()
        location_result["Cluster"] = cluster_result["Cluster"]
        location_result = location_result.apply(pd.to_numeric, errors="coerce").dropna()

        fig, ax = plt.subplots(figsize=(9, 6))
        sns.scatterplot(
            data=location_result,
            x=lon_col,
            y=lat_col,
            hue="Cluster",
            palette="viridis",
            s=35,
            alpha=0.75,
            ax=ax
        )
        ax.set_title("Persebaran Cluster Berdasarkan Koordinat")
        plt.tight_layout()
        st.pyplot(fig)
