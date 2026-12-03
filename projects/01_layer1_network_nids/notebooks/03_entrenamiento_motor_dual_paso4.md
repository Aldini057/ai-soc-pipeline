# Entrenamiento del Motor Dual de Red (Paso 4)

- **Tiempo total de entrenamiento (3 modelos):** `85.16 s` en CPU Intel Core i7-1255U
- **Peso total de los modelos en disco (`models/`):** `12.64 MB`
- **Integridad experimental:** `test.parquet` **NO fue abierto** (`test_set_touched = False`). Todas las métricas aquí corresponden al juez intermedio `val.parquet` (`26,303` flujos).

## 1. Modelo 1A — `Isolation Forest` (Cazador No Supervisado de *Zero-Days*)

- Entrenado en `1.54 s` viendo **únicamente `47,600` flujos Normales** (`0` ataques durante el entrenamiento).
- **ROC-AUC *Zero-Shot* en Validación:** **`0.8815`** (capacidad real de distinguir anomalías sin haber visto jamás un ataque).
- **Familias mejor detectadas sin supervisión (AUC vs. Normal):**
  - `Generic`: `0.9773`
  - `Analysis`: `0.9227`
  - `DoS`: `0.9162`
  - `Backdoor`: `0.9083`
  - `Exploits`: `0.8907`
  - `Worms`: `0.8380`
  - `Reconnaissance`: `0.7332`
  - `Fuzzers`: `0.7210`
  - `Shellcode`: `0.6942`

## 2. Modelo 1B-Binario — `LightGBM` Guardián (*Normal vs. Ataque*)

- Entrenado en `26.32 s` (frenado óptimo por *early stopping* en `1211` árboles).
- **ROC-AUC en Validación:** **`0.9950`** | **PR-AUC:** **`0.9976`**
- Con corte ingenuo `0.50`: Recall = `97.92%`, FPR = `7.15%` *(en el Paso 5 calibraremos el umbral óptimo para reducir drásticamente los falsos positivos)*.

## 3. Modelo 1B-Multiclase — `LightGBM` Especialista de Familias (Pesos Temperados)

- Entrenado en `51.28 s` (`216` árboles) | **Weighted-F1:** `0.8313` | **Macro-F1:** `0.6531`

| Clase / Familia | Peso Aplicado | Recall en Validación |
| :--- | ---: | ---: |
| `Analysis` | `2.39x` | `19.67%` |
| `Backdoor` | `2.55x` | `11.45%` |
| `DoS` | `0.96x` | `40.22%` |
| `Exploits` | `0.75x` | `77.94%` |
| `Fuzzers` | `0.79x` | `78.04%` |
| `Generic` | `0.75x` | `98.03%` |
| `Normal` | `0.75x` | `92.15%` |
| `Reconnaissance` | `1.04x` | `77.57%` |
| `Shellcode` | `3.17x` | `89.41%` |
| `Worms` | `9.38x` | `75.00%` |

## 4. Top 12 Variables Más Importantes (Ganancia de Información en `LightGBM`)

| # | Variable | Gain (%) | Origen |
| ---: | :--- | ---: | :--- |
| 1 | `sttl` | `50.65%` | UNSW-NB15 Base |
| 2 | `ct_state_ttl` | `9.01%` | UNSW-NB15 Base |
| 3 | `ct_srv_dst` | `5.46%` | UNSW-NB15 Base |
| 4 | `bytes_asymmetry_ratio` | `4.03%` | **Ingeniería Paso 3** |
| 5 | `sbytes` | `3.57%` | UNSW-NB15 Base |
| 6 | `ttl_gap` | `2.83%` | **Ingeniería Paso 3** |
| 7 | `ct_srv_src` | `1.78%` | UNSW-NB15 Base |
| 8 | `smean` | `1.61%` | UNSW-NB15 Base |
| 9 | `proto` | `1.51%` | UNSW-NB15 Base |
| 10 | `dttl` | `1.49%` | UNSW-NB15 Base |
| 11 | `ct_dst_src_ltm` | `1.30%` | UNSW-NB15 Base |
| 12 | `service` | `1.26%` | UNSW-NB15 Base |
