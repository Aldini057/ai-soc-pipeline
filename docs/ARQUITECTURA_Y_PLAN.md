# Arquitectura y Plan Maestro — AI-SOC Pipeline

## 1. Visión del Sistema
Este proyecto implementa una arquitectura de **IA Compuesta en Cascada (*Compound / Tiered AI System*)** orientada a Centros de Operaciones de Seguridad (**SOC**). Su objetivo es combinar la velocidad matemática del *Machine Learning* clásico, la comprensión sintáctica del *Deep Learning* ligero y el razonamiento contextual de los *LLMs* locales.

```mermaid
flowchart TD
    A["Tráfico de Red / Logs Entrantes (100% volumen)"] --> B["Proyecto 1 — Capa 1: Sensor Dual de Red\n(LightGBM + Isolation Forest + SHAP)"]
    B -->|"BENIGN (~99% en < 1 ms)"| C["Tráfico descartado (Sin costo extra)"]
    B -->|"SUSPICIOUS / ALERT + Payload"| D["Proyecto 2 — Capa 2: Inspector de Payloads\n(Transformer ligero + OpenVINO)"]
    B -->|"ALERT de Red pura (ej. DoS / PortScan)"| E["Proyecto 3 — Capa 3: Analista IA del SOC\n(LLM Local + RAG MITRE ATT&CK)"]
    D -->|"Evidencia Capa 1 + Capa 2"| E
    E --> F["Reporte Ejecutivo + Táctica MITRE + Regla Sigma"]
```

---

## 2. Reglas de Ingeniería del Proyecto

1. **Aislamiento por Subproyecto:** Cada fase vive en su propia carpeta dentro de `projects/` con sus propios directorios `data/raw`, `data/processed`, `models`, `notebooks` y `src`. Ningún dataset ni modelo de una capa contamina a otra.
2. **Instalación Incremental (*Just-in-Time*):** Solo instalamos las librerías estrictamente necesarias para la etapa activa:
   - **Cimientos (Completado):** `pydantic` (validación de contratos).
   - **Proyecto 1 — Paso 2 (Actual):** `pandas`, `numpy`, `truststore` *(nota técnica: `polars` fue descartado porque Windows Smart App Control bloquea su módulo binario Rust no firmado `polars-runtime-32`; `pandas`/`numpy` integran directo con `scikit-learn`, `lightgbm` y `shap`)*.
   - **Proyecto 1 — Pasos 3–6 (Siguiente):** `pyarrow`, `scikit-learn`, `lightgbm`, `shap`, `joblib`.
   - **Proyecto 2 (Futuro):** `transformers`, `datasets`, `optimum[openvino]`.
   - **Proyecto 3 (Futuro):** `ollama` + motor vectorial ligero para MITRE ATT&CK.
3. **Contrato Único de Comunicación (`shared/schemas.py`):** Ninguna capa pasa diccionarios sueltos sin validar. Toda salida cumple los modelos `Layer1NetworkResult`, `Layer2PayloadResult` y `Layer3SocReport`.
4. **Cero *Data Leakage*:** En todos los entrenamientos se excluyen identificadores fijos del laboratorio (IPs específicas, IDs secuenciales o marcas de tiempo exactas) para garantizar que los modelos aprendan **comportamiento** y no memoricen direcciones.
5. **Métricas Reales de Ciberseguridad:** Nunca optimizamos por *Accuracy* simple. Priorizamos **Recall por familia de ataque**, **Tasa de Falsos Positivos (FPR < 0.5%)** y **latencia en milisegundos**.

---

## 3. Hoja de Ruta Detallada — Proyecto 1 (`01_layer1_network_nids`)

| Fase | Entregable | Estado |
| :--- | :--- | :--- |
| **Paso 1** | Cimientos, entorno `uv` + Python 3.12, subcarpetas aisladas y contrato `shared/schemas.py` | **Completado** |
| **Paso 2** | Descarga del dataset **UNSW-NB15** en `01_layer1_network_nids/data/raw/` e inspección inicial | **Completado** |
| **Paso 3** | Limpieza anti-*leakage*, *Feature Engineering* de red y conversión a `.parquet` | **Completado** |
| **Paso 4** | Entrenamiento del Motor Dual: `Isolation Forest` (anomalías) + `LightGBM` (clasificación de ataques) | **Completado** |
| **Paso 5** | Evaluación estilo SOC (Recall por ataque, ajuste de umbral para controlar FPR y medición de latencia) | **Completado** |
| **Paso 6** | Integración de explicabilidad `TreeSHAP` y emisión real de `Layer1NetworkResult` validado | **Completado** |
