from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier

DATA = Path(__file__).parent / "data"
INDIGO = "#4f46e5"
GRAY = "#cbd5e1"
CLUSTER_COLORS = ["#4f46e5", "#10b981", "#f59e0b"]

st.set_page_config(
    page_title="ML Model Studio - Kelompok 13",
    layout="wide",
    initial_sidebar_state="expanded",
)

# (Gaya tampilan)
st.markdown(
    """
<style>
  .block-container { padding-top: 2.2rem; max-width: 1150px; }
  .badge {
    display: inline-block; padding: 2px 10px; margin-left: 6px;
    font-size: 11px; font-weight: 600; color: #4338ca;
    background: #ede9fe; border-radius: 999px; white-space: nowrap;
  }
  .badge-row { text-align: right; padding-top: 1.1rem; }
  .badge.green { color: #047857; background: #d1fae5; }
  .badge.blue { color: #1d4ed8; background: #dbeafe; }
  .side-title { font-size: 17px; font-weight: 700; margin-bottom: 0; }
  .side-sub { font-size: 12px; color: #6b7280; margin-top: 2px; }
  .side-label { font-size: 12px; letter-spacing: .04em; color: #374151; margin-bottom: 2px; }
  .result-card {
    background: #ecfdf5; border: 1px solid #a7f3d0; border-radius: 8px;
    padding: 12px 14px; margin-bottom: 14px;
  }
  .result-card .k { font-size: 11px; font-weight: 700; letter-spacing: .05em; color: #047857; }
  .result-card .v { font-size: 26px; font-weight: 700; color: #064e3b; line-height: 1.25; }
  .result-card .s { font-size: 12px; color: #047857; }
  .prob-row { margin: 8px 0 2px 0; display: flex; justify-content: space-between; font-size: 13px; }
  .prob-track { background: #e5e7eb; height: 7px; border-radius: 4px; }
  .prob-fill { background: #2b7bd6; height: 7px; border-radius: 4px; }
  .engine {
    display: flex; justify-content: space-between; margin-top: 14px; padding: 8px 12px;
    background: #f3f4f6; border-radius: 6px; font-size: 12px; color: #374151;
  }
  .engine b { font-family: monospace; }
</style>
""",
    unsafe_allow_html=True,
)

# (Spesifikasi dataset)
def feat(col, label, kind="float", step=1.0, fmt="%.2f", lo=None, hi=None):
    return dict(col=col, label=label, kind=kind, step=step, fmt=fmt, lo=lo, hi=hi)

DS = {
    "balance": dict(
        name="Balance Scale",
        target="class",
        cols=["left_weight", "left_distance", "right_weight", "right_distance"],
        feats=[
            feat("left_weight", "L-Weight (1 - 5)", "int", 1, "%d", 1, 5),
            feat("right_weight", "R-Weight (1 - 5)", "int", 1, "%d", 1, 5),
            feat("left_distance", "L-Distance (1 - 5)", "int", 1, "%d", 1, 5),
            feat("right_distance", "R-Distance (1 - 5)", "int", 1, "%d", 1, 5),
        ],
        default=dict(left_weight=4, left_distance=3, right_weight=2, right_distance=1),
        class_names={
            "L": "L - Left (Condong Kiri)",
            "R": "R - Right (Condong Kanan)",
            "B": "B - Balance (Seimbang)",
        },
    ),
    "iris": dict(
        name="Iris",
        target="class",
        cols=["sepal_length", "sepal_width", "petal_length", "petal_width"],
        feats=[
            feat("sepal_length", "Sepal Length (cm)", step=0.1),
            feat("petal_length", "Petal Length (cm)", step=0.1),
            feat("sepal_width", "Sepal Width (cm)", step=0.1),
            feat("petal_width", "Petal Width (cm)", step=0.1),
        ],
        default=dict(sepal_length=5.9, sepal_width=3.0, petal_length=5.1, petal_width=1.8),
        class_names={},
    ),
    "house": dict(
        name="Harga Rumah",
        target="harga_juta",
        cols=["luas_m2", "kamar", "kamar_mandi", "usia_rumah", "jarak_kota_km"],
        feats=[
            feat("luas_m2", "Luas Rumah (m²)", "int", 1, "%d"),
            feat("usia_rumah", "Usia Rumah (tahun)", "int", 1, "%d"),
            feat("kamar", "Jumlah Kamar Tidur", "int", 1, "%d"),
            feat("jarak_kota_km", "Jarak ke Pusat Kota (km)", step=0.1, fmt="%.1f"),
            feat("kamar_mandi", "Jumlah Kamar Mandi", "int", 1, "%d"),
        ],
        default=dict(luas_m2=127, kamar=3, kamar_mandi=2, usia_rumah=12, jarak_kota_km=18.0),
        class_names={},
    ),
    "concrete": dict(
        name="Concrete Data (Kuat Tekan Beton)",
        target="concrete_compressive_strength",
        cols=[
            "cement", "blast_furnace_slag", "fly_ash", "water",
            "superplasticizer", "coarse_aggregate", "fine_aggregate", "age",
        ],
        feats=[
            feat("cement", "Cement (kg/m³)", step=1.0, fmt="%.1f"),
            feat("blast_furnace_slag", "Blast Furnace Slag (kg/m³)", step=1.0, fmt="%.1f"),
            feat("fly_ash", "Fly Ash (kg/m³)", step=1.0, fmt="%.1f"),
            feat("water", "Water (kg/m³)", step=1.0, fmt="%.1f"),
            feat("superplasticizer", "Superplasticizer (kg/m³)", step=0.5, fmt="%.1f"),
            feat("coarse_aggregate", "Coarse Aggregate (kg/m³)", step=1.0, fmt="%.1f"),
            feat("fine_aggregate", "Fine Aggregate (kg/m³)", step=1.0, fmt="%.1f"),
            feat("age", "Umur Beton (hari)", "int", 1, "%d"),
        ],
        default=dict(
            cement=300.0, blast_furnace_slag=0.0, fly_ash=0.0, water=180.0,
            superplasticizer=5.0, coarse_aggregate=1000.0, fine_aggregate=750.0, age=28,
        ),
        class_names={},
    ),
}

# (algoritma -> daftar kunci dataset)
ALGOS = {
    "K-Nearest Neighbors (KNN)": dict(key="knn", datasets=["balance", "iris"]),
    "Gaussian Naive Bayes": dict(key="gnb", datasets=["balance", "iris"]),
    "Linear Regression": dict(key="lr", datasets=["house", "concrete"]),
    "K-Means Clustering": dict(key="kmeans", datasets=["iris"]),
}
ALGO_INFO = {
    "knn": ("Classification", "Instance-based classifier yang memakai jarak Euclidean pada K tetangga terdekat."),
    "gnb": ("Classification", "Probabilistic classifier berbasis Teorema Bayes dengan asumsi distribusi Gaussian."),
    "lr": ("Regression", "Model regresi linear berganda untuk memprediksi nilai numerik kontinu."),
    "kmeans": ("Clustering", "Unsupervised clustering K-Means pada data Iris tanpa memakai label. Jumlah cluster (K) bisa diatur."),
}
ALGO_TITLE = {
    "knn": "K-Nearest Neighbors (KNN)",
    "gnb": "Gaussian Naive Bayes",
    "lr": "Linear Regression",
    "kmeans": "K-Means Clustering",
}
# (Nilai K bawaan (sesuai notebook / hitungan praktikum)
DEFAULT_K = {("knn", "balance"): 14, ("knn", "iris"): 5, ("kmeans", "iris"): 3}
K_RANGE = {"knn": (1, 19), "kmeans": (2, 10)}
ALL_MODELS = [
    ("knn", "balance"), ("knn", "iris"),
    ("gnb", "balance"), ("gnb", "iris"),
    ("lr", "house"), ("lr", "concrete"),
    ("kmeans", "iris"),
]

# (Memuat data)
@st.cache_data
def load_df(ds: str) -> pd.DataFrame:
    if ds == "balance":
        return pd.read_csv(DATA / "balance-scale.csv")
    if ds == "iris":
        return pd.read_csv(DATA / "iris.csv")
    if ds == "house":
        return pd.read_excel(DATA / "DatasetHargaRumah.xlsx")
    df = pd.read_csv(DATA / "Concrete_Data.csv")
    df.columns = DS["concrete"]["cols"] + [DS["concrete"]["target"]]
    return df

def feature_range(ds: str, f: dict):
    df = load_df(ds)
    lo = f["lo"] if f["lo"] is not None else df[f["col"]].min()
    hi = f["hi"] if f["hi"] is not None else df[f["col"]].max()
    if f["kind"] == "int":
        return int(lo), int(hi)
    return float(lo), float(hi)

# (Melatih model (mengikuti pengaturan notebook)
def split_xy(ds, test_size, random_state, dedupe=False, scale=False):
    df = load_df(ds)
    if dedupe:
        df = df.drop_duplicates().reset_index(drop=True)
    X = df[DS[ds]["cols"]].to_numpy()
    y = df[DS[ds]["target"]].to_numpy()
    if y.dtype.kind not in "fiu":
        y = np.asarray(y, dtype=object)  # label teks -> array numpy biasa
    if scale:  # sama seperti notebook: scaler dilatih pada seluruh fitur sebelum split
        X = MinMaxScaler().fit_transform(X)
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def classifier_report(y_test, y_pred, labels):
    rep = classification_report(y_test, y_pred, labels=labels, zero_division=0, output_dict=True)
    return pd.DataFrame(rep).T.round(2)

@st.cache_data
def knn_scan(ds: str):
    """Akurasi KNN untuk K = 1 sampai 19 (sama dengan pencarian K di notebook)."""
    Xtr, Xte, ytr, yte = split_xy(ds, 0.2, 0, scale=(ds == "iris"))
    accs = []
    for kk in range(1, 20):
        m = KNeighborsClassifier(n_neighbors=kk, metric="euclidean").fit(Xtr, ytr)
        accs.append(float(accuracy_score(yte, m.predict(Xte))))
    return accs

@st.cache_data
def kmeans_scan():
    """Inertia (K = 1..10) dan Silhouette (K = 2..10) untuk K-Means pada Iris."""
    X = load_df("iris")[DS["iris"]["cols"]].to_numpy()
    inertias, sils = [], {}
    for kk in range(1, 11):
        km = KMeans(n_clusters=kk, n_init=10, random_state=42).fit(X)
        inertias.append(float(km.inertia_))
        if kk >= 2:
            sils[kk] = float(silhouette_score(X, km.labels_))
    return inertias, sils

def best_k_for(algo: str, ds: str) -> int:
    if algo == "knn":
        accs = knn_scan(ds)
        return int(np.argmax(accs)) + 1  # K pertama dengan akurasi tertinggi
    _, sils = kmeans_scan()
    return max(sils, key=sils.get)

@st.cache_resource
def build(algo: str, ds: str, k: int = 0) -> dict:
    spec = DS[ds]
    B = dict(algo=algo, ds=ds, task=ALGO_INFO[algo][0])

    if algo in ("knn", "gnb"):
        if algo == "knn":
            test = 0.2
            k = k or DEFAULT_K[(algo, ds)]
            model = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
            B["param"] = f"K = {k}"
            B["k"] = k
        else:
            test = 0.2 if ds == "balance" else 0.3
            model = GaussianNB()
            B["param"] = "Non-K"
        use_scaler = algo == "knn" and ds == "iris"  # notebook KNN Iris memakai MinMaxScaler
        Xtr, Xte, ytr, yte = split_xy(ds, test, 0, scale=use_scaler)
        if use_scaler:
            B["scaler"] = MinMaxScaler().fit(load_df(ds)[spec["cols"]].to_numpy())
        model.fit(Xtr, ytr)
        ypred = model.predict(Xte)
        labels = list(model.classes_)
        B.update(
            model=model, n_train=len(Xtr), n_test=len(Xte), labels=labels,
            acc=accuracy_score(yte, ypred),
            cm=confusion_matrix(yte, ypred, labels=labels),
            report=classifier_report(yte, ypred, labels),
            split=f"{int((1 - test) * 100)}% : {int(test * 100)}%",
        )
        B["perf"] = f"Akurasi {B['acc'] * 100:.2f}%"
        B["badges"] = [f"Akurasi: {B['acc'] * 100:.2f}%", B["param"], f"Split: {B['split']}"]
        if algo == "knn":
            B["k_accs"] = knn_scan(ds)
            B["best_k"] = int(np.argmax(B["k_accs"])) + 1

    elif algo == "lr":
        Xtr, Xte, ytr, yte = split_xy(ds, 0.2, 0 if ds == "house" else 42, dedupe=(ds == "concrete"))
        model = LinearRegression().fit(Xtr, ytr)
        ypred = model.predict(Xte)
        mse = mean_squared_error(yte, ypred)
        unit = "Juta" if ds == "house" else "MPa"
        B.update(
            model=model, n_train=len(Xtr), n_test=len(Xte), y_test=yte, y_pred=ypred,
            mae=mean_absolute_error(yte, ypred), mse=mse, rmse=mse ** 0.5,
            r2=r2_score(yte, ypred), unit=unit, split="80% : 20%", param="Non-K",
            coef=pd.DataFrame({"Fitur": spec["cols"], "Koefisien": model.coef_.ravel()}),
            intercept=float(np.ravel(model.intercept_)[0]),
        )
        B["perf"] = f"R² {B['r2']:.4f} (MAE {B['mae']:.2f} {unit})"
        B["badges"] = [f"R²: {B['r2']:.4f}", f"MAE: {B['mae']:.2f} {unit}", "Split: 80% : 20%"]

    else:  # kmeans (Iris)
        k = k or DEFAULT_K[("kmeans", ds)]
        df = load_df("iris")
        X = df[spec["cols"]].to_numpy()
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        labels = km.labels_
        inertias, sils = kmeans_scan()
        ct = pd.crosstab(pd.Series(labels, name="Cluster"), df["class"].astype(str))
        dominant = {int(c): ct.loc[c].idxmax() for c in ct.index}
        B.update(
            model=km, labels_=labels, sil=sils[k], inertias=inertias, sils=sils,
            best_k=max(sils, key=sils.get), k=k, crosstab=ct, dominant=dominant,
            n_train=len(X), n_test=0, split="100% Data", param=f"K = {k}",
        )
        B["perf"] = f"Silhouette {sils[k]:.4f}"
        B["badges"] = [f"Silhouette: {sils[k]:.4f}", f"K = {k}", "Data: 100%"]
    return B

# (Fungsi bantu tampilan)
def show(fig):
    st.pyplot(fig)
    plt.close(fig)

def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8)

def plot_input_vs_mean(ds, values):
    df = load_df(ds)
    names, inp, mean = [], [], []
    for f in DS[ds]["feats"]:
        lo, hi = float(df[f["col"]].min()), float(df[f["col"]].max())
        span = (hi - lo) or 1.0
        names.append(f["label"].split(" (")[0])
        inp.append((values[f["col"]] - lo) / span * 100)
        mean.append((df[f["col"]].mean() - lo) / span * 100)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(x - 0.2, inp, 0.4, color=INDIGO, label="Input Anda")
    ax.bar(x + 0.2, mean, 0.4, color=GRAY, label="Rata-rata Dataset")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("Posisi dalam rentang data (%)", fontsize=8)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.14))
    style_axes(ax)
    fig.tight_layout()
    return fig

def plot_confusion(cm, labels, title):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    short = [str(l).replace("Iris-", "") for l in labels]
    ax.set_xticklabels(short, fontsize=8)
    ax.set_yticklabels(short, fontsize=8)
    ax.set_xlabel("Prediksi", fontsize=9)
    ax.set_ylabel("Aktual", fontsize=9)
    ax.set_title(title, fontsize=10)
    top = cm.max() if cm.max() else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=10,
                    color="white" if cm[i, j] > top / 2 else "#1f2937")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig

def plot_k(accs, k, title, best_k=None):
    ks = list(range(1, len(accs) + 1))
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(ks, accs, marker="o", color=INDIGO, markersize=4)
    ax.scatter([k], [accs[k - 1]], color="#ef4444", zorder=3, s=60, label=f"K dipakai = {k}")
    if best_k is not None and best_k != k:
        ax.scatter([best_k], [accs[best_k - 1]], color="#10b981", zorder=3, s=60, label=f"K terbaik = {best_k}")
    ax.set_xticks(ks)
    ax.set_xlabel("Nilai K", fontsize=9)
    ax.set_ylabel("Akurasi", fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    style_axes(ax)
    fig.tight_layout()
    return fig

def plot_actual_pred(B, title):
    y, p = B["y_test"], B["y_pred"]
    lim = [min(y.min(), p.min()), max(y.max(), p.max())]
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.scatter(y, p, alpha=0.5, color=INDIGO, s=14)
    ax.plot(lim, lim, "--", color="#ef4444", label="Prediksi sempurna (y = x)")
    ax.set_xlabel(f"Aktual ({B['unit']})", fontsize=9)
    ax.set_ylabel(f"Prediksi ({B['unit']})", fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    style_axes(ax)
    fig.tight_layout()
    return fig

def plot_residual(B):
    res = B["y_test"] - B["y_pred"]
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.hist(res, bins=25, color=INDIGO, alpha=0.8)
    ax.axvline(0, color="#ef4444", linestyle="--")
    ax.set_xlabel("Residual (aktual - prediksi)", fontsize=9)
    ax.set_ylabel("Jumlah data", fontsize=9)
    ax.set_title("Distribusi Residual", fontsize=10)
    style_axes(ax)
    fig.tight_layout()
    return fig

def plot_clusters(B, point=None):
    df = load_df("iris")
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    cmap = plt.get_cmap("tab10")
    for c in range(B["k"]):
        m = B["labels_"] == c
        ax.scatter(df.loc[m, "petal_length"], df.loc[m, "petal_width"], s=16,
                   color=cmap(c), alpha=0.7, label=f"Cluster {c}")
    cent = B["model"].cluster_centers_
    ax.scatter(cent[:, 2], cent[:, 3], marker="X", s=130, color="black", label="Centroid")
    if point is not None:
        ax.scatter([point[2]], [point[3]], marker="*", s=260, color="#ef4444",
                   edgecolor="white", zorder=5, label="Input Anda")
    ax.set_xlabel("petal_length (cm)", fontsize=9)
    ax.set_ylabel("petal_width (cm)", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    style_axes(ax)
    fig.tight_layout()
    return fig

def plot_elbow(B):
    ks = list(range(1, len(B["inertias"]) + 1))
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(ks, B["inertias"], marker="o", color=INDIGO, markersize=4)
    ax.scatter([B["k"]], [B["inertias"][B["k"] - 1]], color="#ef4444", zorder=3, label=f"K dipakai = {B['k']}")
    ax.set_xticks(ks)
    ax.set_xlabel("Jumlah cluster (K)", fontsize=9)
    ax.set_ylabel("Inertia", fontsize=9)
    ax.set_title("Metode Elbow", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    style_axes(ax)
    fig.tight_layout()
    return fig

def plot_silhouette(B):
    ks = list(B["sils"].keys())
    vals = [B["sils"][kk] for kk in ks]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(ks, vals, marker="o", color=INDIGO, markersize=4)
    ax.scatter([B["k"]], [B["sils"][B["k"]]], color="#ef4444", zorder=3, s=60, label=f"K dipakai = {B['k']}")
    if B["best_k"] != B["k"]:
        ax.scatter([B["best_k"]], [B["sils"][B["best_k"]]], color="#10b981", zorder=3, s=60,
                   label=f"K terbaik = {B['best_k']}")
    ax.set_xticks(ks)
    ax.set_xlabel("Jumlah cluster (K)", fontsize=9)
    ax.set_ylabel("Silhouette score", fontsize=9)
    ax.set_title("Silhouette untuk Tiap K", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    style_axes(ax)
    fig.tight_layout()
    return fig

def prob_bars(pairs):
    html = ""
    for name, p in pairs:
        html += (
            f'<div class="prob-row"><span>{name}</span><span>{p * 100:.1f}%</span></div>'
            f'<div class="prob-track"><div class="prob-fill" style="width:{p * 100:.1f}%"></div></div>'
        )
    return html

# (Sidebar)
with st.sidebar:
    st.markdown('<p class="side-title">ML Model Studio</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="side-sub">Multi-Algorithm Predictor | Kelompok 13</p>', unsafe_allow_html=True
    )
    st.divider()
    st.markdown('<p class="side-label">SELECT ALGORITHM</p>', unsafe_allow_html=True)
    algo_name = st.radio("Algoritma", list(ALGOS.keys()), label_visibility="collapsed")
    algo = ALGOS[algo_name]["key"]
    ds_options = ALGOS[algo_name]["datasets"]
    ds_label = st.selectbox(
        "Pilih Dataset:",
        [DS[d]["name"] for d in ds_options],
        key=f"dataset_{algo}",
    )
    ds = next(d for d in ds_options if DS[d]["name"] == ds_label)
    # (Pengaturan K (hanya KNN dan K-Means)
    k_value = 0
    if algo in K_RANGE:
        kmin, kmax = K_RANGE[algo]
        kkey = f"k_{algo}_{ds}"
        k_default = DEFAULT_K[(algo, ds)]
        k_best = best_k_for(algo, ds)
        if kkey not in st.session_state:
            st.session_state[kkey] = k_default
        st.markdown('<p class="side-label" style="margin-top:10px">PENGATURAN K</p>', unsafe_allow_html=True)
        k_value = st.number_input("Nilai K", min_value=kmin, max_value=kmax, step=1, key=kkey)
        st.button(
            f"Gunakan K Terbaik (K = {k_best})",
            on_click=lambda key=kkey, v=k_best: st.session_state.__setitem__(key, v),
            key=f"bestk_{algo}_{ds}", use_container_width=True,
        )
    kind, desc = ALGO_INFO[algo]
    st.markdown(
        f'<span class="badge blue" style="margin-left:0">{kind}</span>'
        f'<span class="badge green">Ready</span>',
        unsafe_allow_html=True,
    )
    st.caption(desc)
    st.divider()
    st.caption(
        "Anggota Kelompok 13:\n\n"
        "1. Moh. Furqon Trifansyah\n\n"
        "2. Muhammad Abdurrohman\n\n"
        "3. Ahmad Jihan Syah Fawa"
    )

B = build(algo, ds, int(k_value))
spec = DS[ds]
mid = f"{algo}_{ds}_k{B.get('k', 0)}"

# (Judul)
c_title, c_badge = st.columns([3, 2])
with c_title:
    st.title(f"{ALGO_TITLE[algo]} - {spec['name'].split(' (')[0]}")
with c_badge:
    st.markdown(
        '<div class="badge-row">' + "".join(f'<span class="badge">{b}</span>' for b in B["badges"]) + "</div>",
        unsafe_allow_html=True,
    )
st.caption(desc)

# (Input fitur)
def in_key(col):
    return f"in_{ds}_{col}"


def cast(f, v):
    return int(round(v)) if f["kind"] == "int" else float(round(v, 2))


def reset_inputs():
    for f in spec["feats"]:
        st.session_state[in_key(f["col"])] = cast(f, spec["default"][f["col"]])


def fill_sample():
    df = load_df(ds)
    row = df.sample(1).iloc[0]
    for f in spec["feats"]:
        st.session_state[in_key(f["col"])] = cast(f, row[f["col"]])


def run_prediction():
    st.session_state[f"run_{mid}"] = {f["col"]: st.session_state[in_key(f["col"])] for f in spec["feats"]}


for f in spec["feats"]:  # nilai awal
    if in_key(f["col"]) not in st.session_state:
        st.session_state[in_key(f["col"])] = cast(f, spec["default"][f["col"]])

with st.container(border=True):
    h_left, h_a, h_b = st.columns([2.2, 1, 1])
    with h_left:
        st.subheader("Input Feature Parameters")
        st.caption("Masukkan nilai fitur secara manual atau gunakan tombol contoh data.")
    with h_a:
        st.button("Fill Sample Data", on_click=fill_sample, key=f"fill_{mid}", use_container_width=True)
    with h_b:
        st.button("Reset Inputs", on_click=reset_inputs, key=f"reset_{mid}", use_container_width=True)

    feats = spec["feats"]
    for i in range(0, len(feats), 2):
        cols = st.columns(2)
        for col_ui, f in zip(cols, feats[i:i + 2]):
            lo, hi = feature_range(ds, f)
            with col_ui:
                st.number_input(
                    f["label"], min_value=lo, max_value=hi, step=type(lo)(f["step"]),
                    format=f["fmt"], key=in_key(f["col"]),
                )
    st.button("Run Prediction", type="primary", on_click=run_prediction, key=f"run_btn_{mid}")

# (Output prediksi + visualisasi)
out_l, out_r = st.columns([1, 1.15])
run_vals = st.session_state.get(f"run_{mid}")

with out_l:
    with st.container(border=True):
        st.subheader("Prediction Output")
        if run_vals is None:
            st.info("Isi parameter lalu klik Run Prediction untuk melihat hasil.")
        else:
            x = np.array([[run_vals[c] for c in spec["cols"]]], dtype=float)
            sub = f"Live Inference | {B['n_train']} train / {B['n_test']} test"

            if B["task"] == "Classification":
                model = B["model"]
                x_in = B["scaler"].transform(x) if "scaler" in B else x
                pred = model.predict(x_in)[0]
                proba = model.predict_proba(x_in)[0]
                names = spec["class_names"]
                pred_name = names.get(pred, pred)
                st.markdown(
                    f'<div class="result-card"><div class="k">PREDICTED CLASS</div>'
                    f'<div class="v">{pred_name}</div><div class="s">{sub}</div></div>',
                    unsafe_allow_html=True,
                )
                pairs = sorted(
                    [(names.get(c, c), float(p)) for c, p in zip(model.classes_, proba)],
                    key=lambda t: -t[1],
                )
                st.markdown("**Class Probability Distribution**")
                st.markdown(prob_bars(pairs), unsafe_allow_html=True)
                st.markdown(
                    f'<div class="engine"><span>Inference Engine</span>'
                    f"<b>Confidence: {pairs[0][1] * 100:.1f}%</b></div>",
                    unsafe_allow_html=True,
                )
                if algo == "knn":
                    st.caption(
                        f"Probabilitas KNN = proporsi dari {B['k']} tetangga terdekat yang memiliki kelas tersebut."
                    )

            elif B["task"] == "Regression":
                val = float(B["model"].predict(x)[0])
                if ds == "house":
                    shown = f"Rp {val:,.2f} Juta"
                else:
                    shown = f"{val:.2f} MPa"
                st.markdown(
                    f'<div class="result-card"><div class="k">PREDICTED VALUE</div>'
                    f'<div class="v">{shown}</div><div class="s">{sub}</div></div>',
                    unsafe_allow_html=True,
                )
                m1, m2 = st.columns(2)
                m1.metric("R² (data uji)", f"{B['r2']:.4f}")
                m2.metric("MAE (data uji)", f"{B['mae']:.2f} {B['unit']}")
                st.markdown(
                    f'<div class="engine"><span>Inference Engine</span>'
                    f"<b>Features: {len(spec['cols'])}</b></div>",
                    unsafe_allow_html=True,
                )
                st.caption("Hasil berupa perkiraan. Rata-rata selisih pada data uji sekitar nilai MAE di atas.")

            else:  # kmeans
                km = B["model"]
                cl = int(km.predict(x)[0])
                st.markdown(
                    f'<div class="result-card"><div class="k">ASSIGNED CLUSTER</div>'
                    f'<div class="v">Cluster {cl}</div>'
                    f'<div class="s">Mayoritas anggota cluster: {B["dominant"][cl]} | {sub.split("|")[0].strip()}</div></div>',
                    unsafe_allow_html=True,
                )
                d = np.linalg.norm(km.cluster_centers_ - x, axis=1)
                share = (1 / np.maximum(d, 1e-9)) / (1 / np.maximum(d, 1e-9)).sum()
                pairs = sorted(
                    [(f"Cluster {i} ({B['dominant'][i]}) - jarak {d[i]:.2f}", float(share[i])) for i in range(B["k"])],
                    key=lambda t: -t[1],
                )
                st.markdown("**Kedekatan ke Centroid**")
                st.markdown(prob_bars(pairs), unsafe_allow_html=True)
                st.caption("Persentase dihitung dari 1 / jarak Euclidean ke tiap centroid.")

with out_r:
    with st.container(border=True):
        st.subheader("Model Visualization")
        st.caption("Visualisasi sebaran data dengan posisi input Anda yang ditandai secara interaktif.")
        if B["task"] == "Clustering":
            pt = None if run_vals is None else [run_vals[c] for c in spec["cols"]]
            show(plot_clusters(B, pt))
        else:
            vals = run_vals if run_vals is not None else {f["col"]: st.session_state[in_key(f["col"])] for f in spec["feats"]}
            show(plot_input_vs_mean(ds, vals))
            if run_vals is None:
                st.caption("Menampilkan nilai input saat ini. Klik Run Prediction untuk hasil prediksi.")

# (Grafik evaluasi)
st.subheader("Grafik Evaluasi Training")
with st.container(border=True):
    if B["task"] == "Classification":
        m1, m2, m3 = st.columns(3)
        m1.metric("Accuracy", f"{B['acc']:.4f}")
        m2.metric("Data Latih", B["n_train"])
        m3.metric("Data Uji", B["n_test"])
        g1, g2 = st.columns(2)
        with g1:
            if algo == "knn":
                show(plot_k(B["k_accs"], B["k"], f"Pencarian K Optimal (K={B['k']})", B["best_k"]))
                top = max(B["k_accs"])
                tied = [i + 1 for i, a in enumerate(B["k_accs"]) if a == top]
                st.caption(
                    f"Pencarian K Optimal - KNN (K = 1 sampai 19). Akurasi tertinggi {top:.4f} dicapai pada "
                    f"K = {', '.join(map(str, tied))}. Tombol K Terbaik memilih yang pertama (K = {B['best_k']}). "
                    f"Akurasi pada K = {B['k']}: {B['k_accs'][B['k'] - 1]:.4f}."
                )
            else:
                show(plot_confusion(B["cm"], B["labels"], "Confusion Matrix"))
                st.caption(f"Confusion Matrix - Gaussian NB ({spec['name']})")
        with g2:
            if algo == "knn":
                show(plot_confusion(B["cm"], B["labels"], "Confusion Matrix"))
                st.caption(f"Confusion Matrix - KNN ({spec['name']})")
            else:
                st.markdown("**Classification Report**")
                st.dataframe(B["report"])
        if algo == "knn":
            st.markdown("**Classification Report**")
            st.dataframe(B["report"])
        if algo == "knn" and ds == "iris":
            st.caption("Fitur Iris diskalakan dengan MinMaxScaler sebelum KNN, sama seperti pada notebook.")
        if ds == "balance":
            st.caption(
                "Catatan: kelas B (Seimbang) hanya punya 49 dari 625 data, sehingga sulit dikenali model. "
                "Pada data uji, precision dan recall kelas B bernilai 0."
            )

    elif B["task"] == "Regression":
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("MAE", f"{B['mae']:.2f}")
        m2.metric("MSE", f"{B['mse']:.2f}")
        m3.metric("RMSE", f"{B['rmse']:.2f}")
        m4.metric("R²", f"{B['r2']:.4f}")
        g1, g2 = st.columns(2)
        with g1:
            show(plot_actual_pred(B, "Actual vs Predicted"))
        with g2:
            show(plot_residual(B))
        st.markdown(f"**Koefisien Model** (intercept = {B['intercept']:.4f})")
        st.dataframe(B["coef"].round(4), hide_index=True)

    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Silhouette Score", f"{B['sil']:.4f}")
        m2.metric(f"Inertia (K = {B['k']})", f"{B['inertias'][B['k'] - 1]:.2f}")
        m3.metric("Jumlah Data", B["n_train"])
        g1, g2 = st.columns(2)
        with g1:
            show(plot_elbow(B))
        with g2:
            show(plot_silhouette(B))
        st.markdown("**Cluster vs Kelas Asli**")
        st.dataframe(B["crosstab"])
        st.caption(
            "K-Means tidak memakai label saat belajar. Tabel ini hanya membandingkan hasil cluster "
            "dengan jenis bunga sebenarnya."
        )
        if B["best_k"] != 3:
            st.caption(
                f"Silhouette tertinggi ada di K = {B['best_k']} ({B['sils'][B['best_k']]:.4f}), tetapi data Iris "
                f"sebenarnya terdiri dari 3 jenis bunga, sehingga praktikum memakai K = 3 "
                f"(Silhouette {B['sils'][3]:.4f}). Silakan coba K lain dari sidebar."
            )

# (Referensi dataset & ringkasan)
with st.expander("Dataset & Feature Reference"):
    df = load_df(ds)
    st.write(f"Total baris: {df.shape[0]} | Total kolom: {df.shape[1]}")
    if ds == "concrete":
        st.caption(
            f"Saat pemodelan, {int(df.duplicated().sum())} data duplikat dihapus sehingga tersisa "
            f"{len(df.drop_duplicates())} data."
        )
    st.dataframe(df)

with st.expander(f"Ringkasan Performa Seluruh Model ({len(ALL_MODELS)} Model)"):
    rows = []
    for a, d in ALL_MODELS:
        b = build(a, d)
        rows.append({
            "Algoritma": {"knn": "KNN", "gnb": "Gaussian NB", "lr": "Linear Regression", "kmeans": "K-Means"}[a],
            "Dataset": DS[d]["name"].split(" (")[0] + (" Cluster" if a == "kmeans" else ""),
            "Parameter": b["param"],
            "Split": b["split"],
            "Performa": b["perf"],
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Semua nilai dihitung dari model yang dilatih di aplikasi ini dengan pengaturan sama seperti notebook.")
