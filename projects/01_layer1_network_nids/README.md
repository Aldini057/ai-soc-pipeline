# Proyecto 1 (Capa 1): Sensor Inteligente de Red (NIDS) — COMPLETADO

## Rol dentro de la Arquitectura
Primer filtro ultrarrápido encargado de analizar el 100% de las conexiones de red (`23,230 flujos/seg` en modo ráfaga = `43 µs/flujo`), descartar el tráfico legítimo y escalar hacia las Capas 2 y 3 únicamente eventos sospechosos acompañados de su justificación matemática exacta (`TreeSHAP`).

## Estructura y Entregables de este Subproyecto

### `src/` (Pipeline completo reproducible)
1. [`download_dataset.py`](src/download_dataset.py) — Descarga segura de **UNSW-NB15** compatible con inspección SSL corporativa (`truststore`).
2. [`inspect_dataset.py`](src/inspect_dataset.py) — Radiografía inicial y auditoría de *Data Leakage*.
3. [`preprocess_features.py`](src/preprocess_features.py) — Limpieza anti-*leakage*, creación de 11 variables de física de red TCP/IP y exportación estratificada a Parquet.
4. [`train_dual_engine.py`](src/train_dual_engine.py) — Entrenamiento del Motor Dual (`Isolation Forest` no supervisado + `LightGBM` Guardián Binario + `LightGBM` Multiclase con pesos temperados).
5. [`evaluate_soc_metrics.py`](src/evaluate_soc_metrics.py) — Calibración de umbrales operativos en `Validation` y examen ciego sobre los `82,332` flujos de `Test`.
6. [`sensor_engine.py`](src/sensor_engine.py) — Motor productivo unificado con `TreeSHAP` C++ exacto y emisión de contratos Pydantic `Layer1NetworkResult`.
7. [`demo_layer1_live.py`](src/demo_layer1_live.py) — Verificación del axioma de Shapley, benchmark de latencia en línea y generación de alertas puente en `data/processed/sample_alerts_for_layer2.json`.

### `notebooks/` (Bitácora técnica paso a paso)
- `01_radiografia_paso2.md`
- `02_ingenieria_variables_paso3.md`
- `03_entrenamiento_motor_dual_paso4.md`
- `04_evaluacion_soc_paso5.md`
- `05_explicabilidad_shap_y_cierre_paso6.md`

## Ejecución Rápida de la Demo en Vivo
```powershell
..\..\.venv\Scripts\python.exe src\demo_layer1_live.py
```
