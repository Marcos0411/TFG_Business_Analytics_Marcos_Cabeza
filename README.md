# Anomaly Detection in the S&P 500 using Machine Learning

Autor: Marcos Cabeza Gonzalez

Grado: Business Analytics

Este repositorio contiene la version limpia de entrega del TFG. La estructura se organiza en tres pilares: ingenieria del dato, analisis del dato y modelado, y analisis de negocio.

## Estructura

- `00_Anteproyecto/`: anteproyecto del TFG en Word y PDF.
- `01_Pilar1_Ingenieria_del_Dato/`: memoria del Pilar 1 y figuras asociadas a preparacion, EDA, feature engineering y dashboard.
- `02_Pilar2_Analisis_del_Dato/`: memoria del Pilar 2, metricas finales y figuras de modelado.
- `03_Pilar3_Analisis_de_Negocio/`: resultados del backtest de negocio.
- `notebooks/`: notebooks principales del pipeline analitico.
- `data_final/`: datasets finales, base SQLite y CSV canonico de metricas.
- `scripts/`: scripts ejecutables para reconstruir la base de datos y lanzar el dashboard.

## Notebooks Por Pilar

- Pilar 1: `01_data_preparation.ipynb`, `02_eda.ipynb`, `03_feature_engineering.ipynb`.
- Pilar 2: `04_isolation_forest.ipynb`, `05_lstm_autoencoder.ipynb`, `06_baseline_3sigma.ipynb`, `07_comparativa.ipynb`.
- Pilar 3: `06_backtest.ipynb`.

## Fuente Oficial De Metricas

La fuente oficial de metricas finales es:

```text
data_final/model_metrics_final.csv
```

Ese archivo consolida las metricas finales de Baseline rolling-3sigma, Isolation Forest y LSTM Autoencoder.

## Base De Datos Y Dashboard

La base SQLite final, si esta incluida, es:

```text
data_final/sp500.db
```

Para regenerar la base de datos desde los CSV finales, ejecutar desde la raiz del repositorio:

```bash
python scripts/crear_bbdd.py
```

Para lanzar el dashboard:

```bash
streamlit run scripts/dashboard.py
```

## Nota De Modelado Y Negocio

En el Pilar 2, la LSTM Autoencoder fue el mejor modelo estadistico global segun Average Precision y ROC-AUC. El backtest del Pilar 3 usa senales binarias de Isolation Forest para evaluar una regla simple de gestion del riesgo sobre el periodo de test.
