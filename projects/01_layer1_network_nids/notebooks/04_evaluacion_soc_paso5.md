# Evaluación Estilo SOC Real y Benchmark en `test.parquet` (Paso 5)

## 1. Rendimiento y Latencia en tu CPU (Intel Core i7-1255U)

- **Modo Colector / Micro-Batch (`82,332` flujos completos):** `3.54 s` en total -> **`43.0 µs por flujo`** (**`23,230 conexiones/segundo`**).
- **Modo Tiempo Real Unitario (`1` conexión aislada):** Mediana de **`40.29 ms`** (`p95 = 43.05 ms`), cumpliendo holgadamente la meta de respuesta instantánea.
- **Optimización en Cascada aplicada:** El clasificador pesado de 10 clases solo se ejecuta cuando el filtro rápido detecta sospecha, ahorrando cómputo en todo el tráfico benigno.

## 2. Poder de Separación en Examen Ciego (`test.parquet` — `82,332` flujos nunca vistos)

- **LightGBM Guardián Binario:** `ROC-AUC = 0.9840` | `PR-AUC = 0.9883`
- **Isolation Forest (*Zero-Shot* sin supervisión):** `ROC-AUC = 0.8404`
- **Complementariedad demostrada:** `Isolation Forest` rescató **`33` ataques reales** que quedaban por debajo del corte estricto `ALERT` (`20` incluso por debajo del corte `SUSPICIOUS`).

## 3. Comparativa de Umbrales Operativos (Control de Fatiga de Alertas)

*Nota importante de operación real:* Entre `Training` y `Testing` existe *Distribution Shift* real (cambia la proporción y perfil del tráfico de fondo entre sesiones de captura). Observa cómo al subir el umbral reducimos drásticamente las falsas alarmas:

| Política / Nivel | Recall Ataques | Falsos Positivos (FPR) | Falsas Alarmas / 10k Sanos | Precisión | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Corte Ingenuo (`p >= 0.50`) | `98.41%` | **`26.65%`** | `2665.4` | `81.90%` | `89.40%` |
| Triaje Dual `SUSPICIOUS` (`p >= 0.760` o Anomalía) | `95.88%` | **`15.43%`** | `1543.2` | `88.39%` | `91.98%` |
| Consola SOC `ALERT` (`p >= 0.901`) | `92.78%` | **`6.76%`** | `675.9` | `94.39%` | `93.58%` |
| Bloqueo Directo `CRITICAL` (`p >= 0.968`) | `88.59%` | **`2.13%`** | `212.7` | `98.08%` | `93.09%` |

## 4. Cobertura de Detección por Familia de Ataque en `test.parquet`

En un SOC la pregunta #1 es **¿detectamos la intrusión o pasó inadvertida?** y la #2 es **¿acertamos la familia exacta o una hermana (ej. `Exploits`)?**:

| Familia Real | Flujos Test | Atrapados en Triaje (`SUSPICIOUS+`) | Atrapados en `ALERT` Estricto | Coincidencia Exacta de Familia | Etiqueta Principal Asignada |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `Analysis` | `677` | **`95.57%`** | `92.76%` | `14.03%` | `DoS` |
| `Backdoor` | `583` | **`99.83%`** | `99.49%` | `23.67%` | `DoS` |
| `DoS` | `4,089` | **`99.56%`** | `98.48%` | `20.30%` | `Exploits` |
| `Exploits` | `11,132` | **`98.80%`** | `97.36%` | `72.36%` | `Exploits` |
| `Fuzzers` | `6,062` | **`72.67%`** | `54.24%` | `43.29%` | `Fuzzers` |
| `Generic` | `18,871` | **`99.97%`** | `99.87%` | `97.22%` | `Generic` |
| `Reconnaissance` | `3,496` | **`99.66%`** | `99.08%` | `81.78%` | `Reconnaissance` |
| `Shellcode` | `378` | **`97.35%`** | `91.27%` | `88.89%` | `Shellcode` |
| `Worms` | `44` | **`100.00%`** | `97.73%` | `65.91%` | `Worms` |
