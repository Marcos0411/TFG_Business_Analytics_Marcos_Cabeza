"""
crear_bbdd.py
Construye la base de datos SQLite del proyecto siguiendo un esquema en estrella:
  - dim_fecha     : dimensión de calendario
  - dim_regimen   : dimensión de régimen de volatilidad
  - fact_returns  : tabla de hechos (una fila por sesión bursátil)

La tabla de hechos almacena, para cada sesión, el precio de cierre, el retorno
logarítmico, la etiqueta de anomalía y los scores emitidos por cada modelo.
Las columnas de score solo tienen valor en las sesiones del conjunto de test
(quedan a NULL en el resto), porque los modelos solo puntúan ese tramo.

Uso:
    python crear_bbdd.py
Se ejecuta desde la raíz del repo o desde notebooks/ (autodetecta Data/).
"""

import sqlite3
from pathlib import Path
import pandas as pd


# ============================ CONFIGURACIÓN ============================
def _encontrar_data_dir() -> Path:
    """Localiza la carpeta Data tanto si se ejecuta desde la raíz como desde notebooks/."""
    candidatos = [Path("Data"), Path("../Data"), Path(__file__).resolve().parent / "Data"]
    for c in candidatos:
        if c.exists():
            return c.resolve()
    raise FileNotFoundError(
        "No encuentro la carpeta 'Data'. Ejecuta el script desde la raíz del repo "
        "o ajusta la variable DATA_DIR."
    )


DATA_DIR = _encontrar_data_dir()
SCORES_DIR = DATA_DIR / "scores"
DB_PATH = DATA_DIR / "sp500.db"
FEATURES_CSV = DATA_DIR / "sp500_features.csv"

# CSV de scores -> nombre de la columna que tendrán en la tabla de hechos
SCORES = {
    "score_if": SCORES_DIR / "scores_isolation_forest.csv",
    "score_ae": SCORES_DIR / "scores_lstm_autoencoder.csv",
    "score_baseline": SCORES_DIR / "scores_baseline_3sigma.csv",
}

# Mapeo del régimen de volatilidad. VERIFICA en tu notebook 03 que 0/1/2
# corresponden a baja/normal/alta; si tu codificación es distinta, ajusta aquí.
REGIMEN_NOMBRES = {
    0: ("Baja", "Volatilidad realizada en el tercil inferior"),
    1: ("Normal", "Volatilidad realizada en el tercil intermedio"),
    2: ("Alta", "Volatilidad realizada en el tercil superior"),
}

DIAS_ES = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
# ======================================================================


def _norm_fecha(serie: pd.Series) -> pd.Series:
    """Normaliza cualquier formato de fecha a texto YYYY-MM-DD para alinear los merges."""
    return pd.to_datetime(serie).dt.strftime("%Y-%m-%d")


def cargar_features() -> pd.DataFrame:
    df = pd.read_csv(FEATURES_CSV)
    df = df.rename(columns={"date": "fecha"})
    df["fecha"] = _norm_fecha(df["fecha"])
    cols = ["fecha", "close", "log_return", "label_anomaly", "vol_20d", "vol_regime"]
    faltan = [c for c in cols if c not in df.columns]
    if faltan:
        raise KeyError(f"Faltan columnas esperadas en features: {faltan}")
    return df[cols].copy()


def cargar_scores() -> dict[str, pd.DataFrame]:
    out = {}
    for col, ruta in SCORES.items():
        s = pd.read_csv(ruta)
        s["fecha"] = _norm_fecha(s["fecha"])
        s = s[["fecha", "score"]].rename(columns={"score": col})
        out[col] = s
    return out


def construir_tablas():
    feats = cargar_features()
    scores = cargar_scores()

    # --- Tabla de hechos: features + scores (LEFT JOIN: NULL fuera de test) ---
    fact = feats.copy()
    for col, s in scores.items():
        fact = fact.merge(s, on="fecha", how="left")

    fact["vol_regime"] = fact["vol_regime"].round().astype("Int64")

    # --- dim_fecha ---
    f = pd.to_datetime(fact["fecha"])
    dim_fecha = pd.DataFrame({
        "fecha": fact["fecha"],
        "anio": f.dt.year,
        "mes": f.dt.month,
        "dia": f.dt.day,
        "dia_semana": f.dt.dayofweek,
        "nombre_dia": f.dt.dayofweek.map(lambda i: DIAS_ES[i]),
        "trimestre": f.dt.quarter,
    }).drop_duplicates("fecha")

    # --- dim_regimen (solo los regímenes presentes en los datos) ---
    presentes = sorted(int(v) for v in fact["vol_regime"].dropna().unique())
    filas_reg = []
    for rid in presentes:
        nombre, desc = REGIMEN_NOMBRES.get(rid, (f"Régimen {rid}", "Sin descripción"))
        filas_reg.append((rid, nombre, desc))
    dim_regimen = pd.DataFrame(filas_reg, columns=["id_regimen", "nombre", "descripcion"])

    # --- fact_returns final con la FK al régimen ---
    fact = fact.rename(columns={"vol_regime": "id_regimen"})
    fact["id_hecho"] = range(1, len(fact) + 1)
    fact = fact[[
        "id_hecho", "fecha", "close", "log_return", "label_anomaly",
        "score_if", "score_ae", "score_baseline", "id_regimen",
    ]]
    return fact, dim_fecha, dim_regimen


def escribir_sqlite(fact, dim_fecha, dim_regimen):
    if DB_PATH.exists():
        DB_PATH.unlink()  # reconstrucción limpia
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON;")

    con.executescript("""
        CREATE TABLE dim_fecha (
            fecha       TEXT PRIMARY KEY,
            anio        INTEGER NOT NULL,
            mes         INTEGER NOT NULL,
            dia         INTEGER NOT NULL,
            dia_semana  INTEGER NOT NULL,
            nombre_dia  TEXT    NOT NULL,
            trimestre   INTEGER NOT NULL
        );
        CREATE TABLE dim_regimen (
            id_regimen  INTEGER PRIMARY KEY,
            nombre      TEXT NOT NULL,
            descripcion TEXT
        );
        CREATE TABLE fact_returns (
            id_hecho      INTEGER PRIMARY KEY,
            fecha         TEXT    NOT NULL,
            close         REAL,
            log_return    REAL,
            label_anomaly INTEGER,
            score_if      REAL,
            score_ae      REAL,
            score_baseline REAL,
            id_regimen    INTEGER,
            FOREIGN KEY (fecha)      REFERENCES dim_fecha (fecha),
            FOREIGN KEY (id_regimen) REFERENCES dim_regimen (id_regimen)
        );
    """)

    # Las dimensiones primero (las referencia la tabla de hechos)
    dim_fecha.to_sql("dim_fecha", con, if_exists="append", index=False)
    dim_regimen.to_sql("dim_regimen", con, if_exists="append", index=False)
    fact.to_sql("fact_returns", con, if_exists="append", index=False)

    con.commit()
    return con


def verificar(con):
    cur = con.cursor()
    print("\n===== VERIFICACIÓN =====")
    for t in ("dim_fecha", "dim_regimen", "fact_returns"):
        n = cur.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        print(f"{t:14s}: {n} filas")

    print("\nDimensión de régimen:")
    for fila in cur.execute("SELECT * FROM dim_regimen ORDER BY id_regimen"):
        print("  ", fila)

    print("\nScores no nulos (deben coincidir con el nº de sesiones de test de cada modelo):")
    for col in ("score_if", "score_ae", "score_baseline"):
        n = cur.execute(f"SELECT COUNT(*) FROM fact_returns WHERE {col} IS NOT NULL").fetchone()[0]
        print(f"  {col:15s}: {n}")

    rango = cur.execute("SELECT MIN(fecha), MAX(fecha) FROM fact_returns").fetchone()
    print(f"\nRango de fechas: {rango[0]} -> {rango[1]}")

    print("\nConsulta de ejemplo (tasa de anomalías reales por régimen):")
    q = """
        SELECT r.nombre,
               COUNT(*)                       AS sesiones,
               SUM(f.label_anomaly)           AS anomalias,
               ROUND(100.0*SUM(f.label_anomaly)/COUNT(*), 2) AS pct
        FROM fact_returns f
        JOIN dim_regimen r ON f.id_regimen = r.id_regimen
        GROUP BY r.nombre
        ORDER BY pct DESC;
    """
    for fila in cur.execute(q):
        print("  ", fila)
    print("========================\n")


if __name__ == "__main__":
    print(f"Data dir : {DATA_DIR}")
    print(f"Base de datos -> {DB_PATH}")
    fact, dim_fecha, dim_regimen = construir_tablas()
    con = escribir_sqlite(fact, dim_fecha, dim_regimen)
    verificar(con)
    con.close()
    print("Base de datos creada correctamente.")