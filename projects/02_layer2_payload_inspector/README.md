# Proyecto 2 (Capa 2): Inspector Profundo de Payloads y URLs

## Rol dentro de la Arquitectura
Segundo filtro especializado en **lenguaje/código**. Solo entra en acción cuando la **Capa 1** marca una conexión como sospechosa (`escalate_to_layer2 = True`) o cuando existe una URL, petición HTTP o línea de comando por inspeccionar.

## Qué se entrenará en esta fase
- *Fine-tuning* de un modelo Transformer ligero (`DistilBERT` / `MiniLM` o `SetFit`) para detectar **Phishing, SQL Injection, XSS y comandos ofuscados** que evaden expresiones regulares tradicionales.
- Exportación y aceleración a **ONNX / OpenVINO** para inferencia en milisegundos sobre CPU Intel.

## Estructura de este subproyecto
- `data/raw/` y `data/processed/`: Datasets públicos de URLs y payloads maliciosos vs. benignos.
- `models/`: Pesos ajustados y grafo exportado a ONNX/OpenVINO.
- `notebooks/`: Experimentos de tokenización, curvas Precision-Recall y pruebas de evasión.
- `src/`: Entrenamiento, exportación e inferencia.

## Contrato de Salida
Produce objetos `Layer2PayloadResult` definidos en [`shared/schemas.py`](../../shared/schemas.py).
