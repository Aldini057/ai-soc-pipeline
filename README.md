# AI-SOC Pipeline — Sistema Modular de Detección y Triaje en Cascada

Proyecto de I+D (Innovación en Ciberseguridad) diseñado para ejecutarse **100% en local (*On-Premise*)** sobre hardware empresarial estándar (CPU Intel Core i7 + 32 GB RAM), garantizando baja latencia y confidencialidad total de datos.

## Filosofía Arquitectónica
En lugar de procesar millones de eventos crudos en un único modelo pesado, el sistema divide el trabajo en **3 subproyectos independientes conectados por un contrato JSON estricto** ([`shared/schemas.py`](shared/schemas.py)):

1. **[`projects/01_layer1_network_nids/`](projects/01_layer1_network_nids/)** — **Sensor Dual de Red (ML Tabular + Anomalías):** Filtra el 99% del tráfico en `< 1 ms` usando `LightGBM`, `Isolation Forest` y explicabilidad `SHAP`.
2. **[`projects/02_layer2_payload_inspector/`](projects/02_layer2_payload_inspector/)** — **Inspector de Payloads/URLs (Deep Learning NLP):** Analiza peticiones HTTP, URLs y comandos sospechosos con un Transformer ligero optimizado con `OpenVINO`.
3. **[`projects/03_layer3_soc_llm/`](projects/03_layer3_soc_llm/)** — **Analista IA del SOC (LLM Local + MITRE ATT&CK):** Correlaciona la evidencia de las capas previas, mapea la técnica de ataque y redacta el reporte técnico y de mitigación.

## Estructura General del Repositorio

```text
ai-soc-pipeline/
├── pyproject.toml                       # Dependencias gestionadas incrementalmente con uv
├── uv.toml                              # Configuración de certificados nativos de Windows
├── docs/
│   └── ARQUITECTURA_Y_PLAN.md           # Diseño detallado, flujo de datos y hoja de ruta
├── shared/
│   └── schemas.py                       # Contratos Pydantic compartidos entre las 3 capas
└── projects/                            # Subproyectos aislados (datos, modelos y código propios)
    ├── 01_layer1_network_nids/
    ├── 02_layer2_payload_inspector/
    └── 03_layer3_soc_llm/
```

## Comandos Rápidos

Validar el contrato arquitectónico entre capas:
```powershell
uv run python -m shared.schemas
```
