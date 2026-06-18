"""
generar_figuras_bbdd.py
Genera las figuras del cuadro de mando como PNG limpios de alta calidad,
leyendo directamente de la base de datos sp500.db (no de capturas de pantalla).

Salida (en outputs/dashboard/):
  - fig_serie_anomalias.png   : precio de cierre con anomalías etiquetadas
  - fig_detecciones_modelos.png: detecciones de Isolation Forest y LSTM AE
  - fig_regimen.png           : tasa de anomalías por régimen de volatilidad

Uso:
    python generar_figuras_bbdd.py
"""

import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------- rutas -----------------
def _db():
    for c in [Path("Data/sp500.db"), Path("../Data/sp500.db"), Path(__file__).resolve().parent / "Data/sp500.db"]:
        if c.exists():
            return c.resolve()
    raise FileNotFoundError("No encuentro Data/sp500.db. Ejecuta antes crear_bbdd.py.")

def _outdir():
    base = Path("outputs") if Path("outputs").exists() else Path("../outputs")
    d = base / "dashboard"
    d.mkdir(parents=True, exist_ok=True)
    return d

OUT = _outdir()
MODELOS = {"Isolation Forest": ("score_if", "#e07b00"), "LSTM Autoencoder": ("score_ae", "#2ca02c")}

# ----------------- datos -----------------
con = sqlite3.connect(_db())
df = pd.read_sql_query("""
    SELECT f.fecha, f.close, f.log_return, f.label_anomaly,
           f.score_if, f.score_ae, r.nombre AS regimen
    FROM fact_returns f JOIN dim_regimen r ON f.id_regimen = r.id_regimen
    ORDER BY f.fecha;
""", con)
con.close()
df["fecha"] = pd.to_datetime(df["fecha"])

plt.rcParams.update({
    "font.family": "DejaVu Serif", "font.size": 11,
    "axes.grid": True, "grid.alpha": 0.25, "axes.edgecolor": "#666",
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
})

# ----------------- 1. serie + anomalías etiquetadas -----------------
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.plot(df["fecha"], df["close"], color="#1f4e79", linewidth=0.9, label="Precio de cierre")
anom = df[df["label_anomaly"] == 1]
ax.scatter(anom["fecha"], anom["close"], color="#d62728", s=14, zorder=3, label=f"Anomalía etiquetada (n={len(anom)})")
ax.set_title("S&P 500 — Precio de cierre y eventos anómalos etiquetados", fontweight="bold")
ax.set_ylabel("Precio de cierre (USD)")
ax.legend(frameon=True, framealpha=0.9)
fig.savefig(OUT / "fig_serie_anomalias.png")
plt.close(fig)

# ----------------- 2. detecciones de los modelos -----------------
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.plot(df["fecha"], df["close"], color="#1f4e79", linewidth=0.8, label="Precio de cierre")
for nombre, (col, color) in MODELOS.items():
    test = df[df[col].notna()]
    if test.empty:
        continue
    umbral = np.percentile(test[col], 95)
    det = test[test[col] >= umbral]
    ax.scatter(det["fecha"], det["close"], s=22, color=color, zorder=3,
               edgecolors="white", linewidths=0.3, label=f"{nombre} (n={len(det)})")
ax.set_title("Detecciones de cada modelo sobre la serie (umbral: percentil 95)", fontweight="bold")
ax.set_ylabel("Precio de cierre (USD)")
ax.legend(frameon=True, framealpha=0.9)
fig.savefig(OUT / "fig_detecciones_modelos.png")
plt.close(fig)

# ----------------- 3. tasa de anomalías por régimen -----------------
res = (df.groupby("regimen")
         .agg(sesiones=("label_anomaly", "size"), anomalias=("label_anomaly", "sum"))
         .reset_index())
res["pct"] = 100 * res["anomalias"] / res["sesiones"]
orden = {"Alta": 0, "Normal": 1, "Baja": 2}
res = res.sort_values("regimen", key=lambda s: s.map(orden))
colores = {"Alta": "#d62728", "Normal": "#e07b00", "Baja": "#2ca02c"}

fig, ax = plt.subplots(figsize=(7, 4.2))
barras = ax.bar(res["regimen"], res["pct"], color=[colores[r] for r in res["regimen"]], width=0.6)
for b, p in zip(barras, res["pct"]):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.2, f"{p:.1f}%", ha="center", fontweight="bold")
ax.set_title("Tasa de sesiones anómalas por régimen de volatilidad", fontweight="bold")
ax.set_ylabel("% de sesiones anómalas")
ax.set_ylim(0, res["pct"].max() * 1.18)
ax.grid(axis="x", alpha=0)
fig.savefig(OUT / "fig_regimen.png")
plt.close(fig)

print("Figuras generadas en:", OUT)
for f in ["fig_serie_anomalias.png", "fig_detecciones_modelos.png", "fig_regimen.png"]:
    print("  -", f)
