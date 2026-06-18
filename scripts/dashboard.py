"""
dashboard.py
Cuadro de mando interactivo del proyecto (Streamlit).

Lee directamente de la base de datos SQLite (sp500.db) construida por
crear_bbdd.py: no consume los CSV intermedios, sino la tabla de hechos
fact_returns cruzada con las dimensiones. Así el dato visualizado es el
mismo que se cargó tras la transformación, en un único flujo trazable.

Ejecución:
    streamlit run dashboard.py
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

try:
    from sklearn.metrics import average_precision_score, roc_auc_score
    SKLEARN = True
except ImportError:
    SKLEARN = False


# ----------------------------- Datos -----------------------------
def _db_path() -> Path:
    for c in [Path("Data/sp500.db"), Path("../Data/sp500.db"),
              Path(__file__).resolve().parent / "Data/sp500.db"]:
        if c.exists():
            return c.resolve()
    raise FileNotFoundError("No encuentro Data/sp500.db. Ejecuta antes crear_bbdd.py.")


MODELOS = {
    "Isolation Forest": "score_if",
    "LSTM Autoencoder": "score_ae",
    "Baseline 3σ": "score_baseline",
}


@st.cache_data
def cargar_datos() -> pd.DataFrame:
    con = sqlite3.connect(_db_path())
    q = """
        SELECT f.fecha, f.close, f.log_return, f.label_anomaly,
               f.score_if, f.score_ae, f.score_baseline,
               r.nombre AS regimen
        FROM fact_returns f
        JOIN dim_regimen r ON f.id_regimen = r.id_regimen
        ORDER BY f.fecha;
    """
    df = pd.read_sql_query(q, con)
    con.close()
    df["fecha"] = pd.to_datetime(df["fecha"])
    return df


def metricas_por_modelo(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula AP y ROC-AUC en vivo sobre el subconjunto puntuado (test) de cada modelo."""
    filas = []
    for nombre, col in MODELOS.items():
        sub = df[df[col].notna()]
        if sub.empty:
            continue
        y, s = sub["label_anomaly"].values, sub[col].values
        ap = average_precision_score(y, s) if SKLEARN else np.nan
        auc = roc_auc_score(y, s) if (SKLEARN and y.min() != y.max()) else np.nan
        filas.append({
            "Modelo": nombre,
            "Sesiones evaluadas": len(sub),
            "Anomalías reales": int(y.sum()),
            "Average Precision": round(ap, 3),
            "ROC-AUC": round(auc, 3),
        })
    return pd.DataFrame(filas)


# ----------------------------- Interfaz -----------------------------
st.set_page_config(page_title="Detección de anomalías · S&P 500", layout="wide")
st.title("Detección de anomalías en el S&P 500")
st.caption("Cuadro de mando alimentado directamente desde la base de datos SQLite del proyecto.")

df = cargar_datos()

# --- Filtros (sidebar) ---
st.sidebar.header("Filtros")
fmin, fmax = df["fecha"].min().date(), df["fecha"].max().date()
rango = st.sidebar.slider("Periodo", min_value=fmin, max_value=fmax, value=(fmin, fmax))
regimenes = sorted(df["regimen"].unique())
sel_reg = st.sidebar.multiselect("Régimen de volatilidad", regimenes, default=regimenes)

mask = (df["fecha"].dt.date >= rango[0]) & (df["fecha"].dt.date <= rango[1]) & (df["regimen"].isin(sel_reg))
d = df[mask].copy()

st.sidebar.metric("Sesiones seleccionadas", len(d))
st.sidebar.metric("Anomalías reales en selección", int(d["label_anomaly"].sum()))

tab1, tab2, tab3 = st.tabs(["Serie y anomalías", "Comparativa de modelos", "Análisis por régimen"])

# --- Tab 1: serie + anomalías reales ---
with tab1:
    st.subheader("Precio de cierre y eventos anómalos")
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(d["fecha"], d["close"], color="#1f77b4", linewidth=0.9, label="Cierre")
    anom = d[d["label_anomaly"] == 1]
    ax.scatter(anom["fecha"], anom["close"], color="#d62728", s=18, zorder=3,
               label=f"Anomalía etiquetada (n={len(anom)})")
    ax.set_ylabel("Precio de cierre")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    st.pyplot(fig)

    st.subheader("Retorno logarítmico diario")
    fig2, ax2 = plt.subplots(figsize=(12, 3))
    ax2.plot(d["fecha"], d["log_return"], color="#555", linewidth=0.6)
    ax2.scatter(anom["fecha"], anom["log_return"], color="#d62728", s=14, zorder=3)
    ax2.axhline(0, color="k", linewidth=0.5)
    ax2.set_ylabel("log-return")
    ax2.grid(alpha=0.3)
    st.pyplot(fig2)

# --- Tab 2: comparativa de modelos ---
with tab2:
    st.subheader("Métricas de detección (conjunto de test)")
    if not SKLEARN:
        st.warning("scikit-learn no está instalado; no puedo calcular AP/ROC-AUC. Instala con: pip install scikit-learn")
    met = metricas_por_modelo(df)  # sobre todo el test, no afectado por filtros
    st.dataframe(met, hide_index=True, use_container_width=True)
    st.caption("Métricas recalculadas en vivo desde la base de datos; deben coincidir con las de la memoria.")

    st.subheader("Detecciones de cada modelo sobre la serie")
    pct = st.slider("Percentil de corte del score", 80, 99, 95,
                    help="Una sesión se marca como detectada si su score supera este percentil dentro del test.")
    modelos_sel = st.multiselect("Modelos a mostrar", list(MODELOS.keys()),
                                 default=["Isolation Forest", "LSTM Autoencoder"])
    fig3, ax3 = plt.subplots(figsize=(12, 4.5))
    ax3.plot(d["fecha"], d["close"], color="#1f77b4", linewidth=0.8, label="Cierre")
    colores = {"Isolation Forest": "#ff7f0e", "LSTM Autoencoder": "#2ca02c", "Baseline 3σ": "#9467bd"}
    for m in modelos_sel:
        col = MODELOS[m]
        test = df[df[col].notna()]
        if test.empty:
            continue
        umbral = np.percentile(test[col], pct)
        det = d[(d[col].notna()) & (d[col] >= umbral)]
        ax3.scatter(det["fecha"], det["close"], s=22, color=colores[m], zorder=3,
                    label=f"{m} (n={len(det)})")
    ax3.set_ylabel("Precio de cierre")
    ax3.legend(loc="upper left")
    ax3.grid(alpha=0.3)
    st.pyplot(fig3)

# --- Tab 3: análisis por régimen ---
with tab3:
    st.subheader("Tasa de anomalías por régimen de volatilidad")
    resumen = (d.groupby("regimen")
                 .agg(Sesiones=("label_anomaly", "size"),
                      Anomalias=("label_anomaly", "sum"))
                 .reset_index())
    resumen["% anómalas"] = (100 * resumen["Anomalias"] / resumen["Sesiones"]).round(2)
    orden = {"Alta": 0, "Normal": 1, "Baja": 2}
    resumen = resumen.sort_values("regimen", key=lambda s: s.map(orden))
    st.dataframe(resumen, hide_index=True, use_container_width=True)

    fig4, ax4 = plt.subplots(figsize=(7, 3.5))
    ax4.bar(resumen["regimen"], resumen["% anómalas"], color=["#d62728", "#ff7f0e", "#2ca02c"])
    ax4.set_ylabel("% de sesiones anómalas")
    ax4.grid(alpha=0.3, axis="y")
    st.pyplot(fig4)
    st.caption("Las anomalías se concentran en el régimen de volatilidad alta, "
               "lo que confirma la coherencia del etiquetado.")