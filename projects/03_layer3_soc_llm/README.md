# Proyecto 3 (Capa 3): Analista IA del SOC (LLM Local + MITRE ATT&CK)

## Rol dentro de la Arquitectura
Tercer eslabón de la cascada. Actúa como un **Analista Senior Automatizado** exclusivamente sobre el porcentaje mínimo de incidentes reales confirmados por las Capas 1 y 2.

## Qué se construirá en esta fase
- Integración con un **LLM local privado** (vía `Ollama`, aprovechando los 32 GB de RAM sin enviar logs fuera de la empresa).
- Enriquecimiento con la matriz **MITRE ATT&CK** (RAG ligero) para identificar Táctica y Técnica exactas.
- Generación estructurada (`Layer3SocReport`) con diagnóstico ejecutivo en español, pasos de mitigación y borrador de regla **Sigma**.

## Contrato de Salida
Produce objetos `Layer3SocReport` definidos en [`shared/schemas.py`](../../shared/schemas.py).
