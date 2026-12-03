"""
Paso 6B — Validación Matemática TreeSHAP, Benchmark Unitario Optimizado y Simulación en Vivo.

Este script cierra el Proyecto 1 (Capa 1):
1. Verifica el Axioma de Aditividad de Shapley:
   `sigmoid(base_value + sum(shap_values)) == attack_probability` con error < 1e-6.
2. Mide la nueva latencia en tiempo real de 1 flujo individual (incluyendo TreeSHAP y validación Pydantic)
   tras optimizar `n_jobs=1` para eventos unitarios.
3. Simula una muestra realista de flujos extraídos de `test.parquet` (Tráfico Normal, Reconnaissance,
   Exploits, Worms, Fuzzers y un rescate Zero-Day de Isolation Forest) y exporta las alertas JSON
   validadas en `data/processed/sample_alerts_for_layer2.json`, listas para alimentar la Capa 2.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from sensor_engine import NetworkSensorEngine, _sigmoid

PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
SAMPLE_ALERTS_PATH = PROCESSED_DIR / "sample_alerts_for_layer2.json"
REPORT_PATH = PROJECT_DIR / "notebooks" / "05_explicabilidad_shap_y_cierre_paso6.md"


def main() -> None:
    print("=" * 78)
    print("PASO 6 — CIERRE DE CAPA 1: TREESHAP EXACTO + CONTRATOS + LATENCIA OPTIMIZADA")
    print("=" * 78)

    engine = NetworkSensorEngine(top_k_shap=4)
    df_test = pd.read_parquet(PROCESSED_DIR / "test.parquet")

    # =========================================================================
    # 1. VERIFICACIÓN MATEMÁTICA DEL AXIOMA DE ADITIVIDAD DE SHAPLEY
    # =========================================================================
    print("\n[1/3] Verificando exactitud matemática de TreeSHAP (Axioma de Aditividad)...")
    sample_check = engine._align_categoricals(df_test.iloc[:200].copy())[engine.lgbm_features]
    probs_model = engine.lgbm_bin.predict_proba(sample_check)[:, 1]
    shap_mat, base_vals = engine.compute_exact_treeshap(sample_check)
    reconstructed_probs = _sigmoid(base_vals + shap_mat.sum(axis=1))
    max_abs_err = float(np.max(np.abs(probs_model - reconstructed_probs)))
    assert max_abs_err < 1e-6, f"Error de aditividad SHAP inesperado: {max_abs_err}"
    print(
        f"  -> SUPERADO: Error máximo entre probabilidad real y suma TreeSHAP = {max_abs_err:.2e} (< 1e-6)"
    )

    # =========================================================================
    # 2. BENCHMARK DE LATENCIA UNITARIA EN TIEMPO REAL (CON TREESHAP + PYDANTIC)
    # =========================================================================
    print("\n[2/3] Midiendo latencia unitaria optimizada (1 flujo + TreeSHAP + JSON Pydantic)...")
    attack_row = df_test[df_test["attack_cat"] == "Exploits"].iloc[[0]]
    benign_row = df_test[(df_test["label"] == 0) & (df_test["service"] == "http")].iloc[[0]]

    # Warm-up
    _ = engine.inspect_processed_dataframe(attack_row)

    benign_times_ms = []
    alert_times_ms = []
    for _ in range(150):
        t0 = time.perf_counter()
        _ = engine.inspect_processed_dataframe(benign_row)
        benign_times_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        _ = engine.inspect_processed_dataframe(attack_row)
        alert_times_ms.append((time.perf_counter() - t1) * 1000.0)

    med_benign_ms = float(np.median(benign_times_ms))
    med_alert_ms = float(np.median(alert_times_ms))
    print(
        f"  -> Latencia 1 flujo BENIGNO  (filtrado rápido): mediana = {med_benign_ms:.2f} ms (antes: 40.29 ms)"
    )
    print(
        f"  -> Latencia 1 flujo ALERTA (+10 clases + SHAP): mediana = {med_alert_ms:.2f} ms"
    )

    # =========================================================================
    # 3. SIMULACIÓN DE ESCENARIOS REALES DE TEST Y PUENTE HACIA CAPA 2 / CAPA 3
    # =========================================================================
    print("\n[3/3] Simulando eventos reales de Test y generando alertas JSON estándar...")
    scenarios_idx: list[int] = []
    scenario_labels: list[str] = []

    wanted_families = ["Reconnaissance", "Exploits", "Worms", "Fuzzers", "Shellcode"]
    # Primero agregamos una conexión HTTP legítima típica de usuario
    clean_http_idx = int(
        df_test.index[(df_test["attack_cat"] == "Normal") & (df_test["service"] == "http")][0]
    )
    scenarios_idx.append(clean_http_idx)
    scenario_labels.append(f"Caso real Normal HTTP legítimo (Test fila #{clean_http_idx})")

    for fam in wanted_families:
        idx = int(df_test.index[df_test["attack_cat"] == fam][0])
        scenarios_idx.append(idx)
        scenario_labels.append(f"Caso real {fam} (Test fila #{idx})")

    sim_df = df_test.loc[scenarios_idx].reset_index(drop=True)

    # Simulamos muestras opcionales de payload HTTP/comando en los flujos de aplicación para mostrar el puente a Capa 2
    mock_payloads = {
        2: "POST /cgi-bin/user.sh HTTP/1.1 | User-Agent: () { :;}; /bin/bash -c 'cat /etc/passwd'",
        4: "GET /search.php?q=AAAA%00%ff%fe' OR 1=1-- HTTP/1.1",
    }

    envelopes = engine.inspect_processed_dataframe(
        sim_df, flow_id_prefix="flw_test", payload_samples=mock_payloads
    )

    serialized_alerts = []
    for label_desc, env in zip(scenario_labels, envelopes):
        l1 = env.layer1
        print(
            f"\n  [{label_desc}]\n"
            f"    Veredicto: {l1.verdict.value:<10} | Predicción: {l1.predicted_attack:<16} | "
            f"P(ataque)={l1.attack_probability:.4f} | Anomalía={l1.anomaly_score:.4f} | "
            f"Escalar a Capa 2={l1.escalate_to_layer2}"
        )
        for ind in l1.top_indicators[:3]:
            print(
                f"      * SHAP +{ind.shap_impact:.3f} -> {ind.feature} = {ind.value} ({ind.description})"
            )
        if l1.verdict.value != "BENIGN":
            serialized_alerts.append(json.loads(env.model_dump_json()))

    SAMPLE_ALERTS_PATH.write_text(
        json.dumps(serialized_alerts, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Documentar cierre del Paso 6
    md = [
        "# Explicabilidad Exacta `TreeSHAP` y Cierre de Capa 1 (Paso 6)\n",
        "## 1. Decisiones Clave de Ingeniería Productiva\n",
        f"- **Exactitud matemática verificada:** El motor C++ `TreeSHAP` integrado en `LightGBM` reconstruye la probabilidad de cada predicción con un error máximo de **`{max_abs_err:.2e}`** (cero paquetes JIT externos requeridos).",
        f"- **Optimización de latencia unitaria (`40.29 ms` → `{med_benign_ms:.2f} ms`):** Al desactivar la sobrecarga multiproceso para llamadas individuales (`n_jobs = 1` cuando el lote `< 512`), un flujo benigno se descarta en **`{med_benign_ms:.2f} ms`** y un ataque completo (3 modelos + TreeSHAP + contrato JSON Pydantic) se explica en **`{med_alert_ms:.2f} ms`**.\n",
        "## 2. Ejemplo Real de Alerta Emitida hacia Capa 2 y Capa 3\n",
        "Archivo generado y listo para las siguientes fases: `data/processed/sample_alerts_for_layer2.json`.\n",
        "```json",
        json.dumps(serialized_alerts[1], indent=2, ensure_ascii=False),
        "```\n",
    ]
    REPORT_PATH.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"\n[ALERTAS PUENTE GUARDADAS EN] {SAMPLE_ALERTS_PATH} ({len(serialized_alerts)} incidentes listos para Capa 2)")
    print(f"[REPORTE FINAL PASO 6 EN]     {REPORT_PATH}")


if __name__ == "__main__":
    main()
