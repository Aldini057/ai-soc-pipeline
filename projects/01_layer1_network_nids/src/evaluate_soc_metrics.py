"""
Paso 5 — Evaluación Estilo SOC Real, Calibración de Umbrales Operativos y Benchmark de Latencia.

Principios rigurosos de operación SOC aplicados:
1. PROHIBIDO CALIBRAR EN TEST:
   - Todos los umbrales (`ALERT`, `CRITICAL`, `SUSPICIOUS` y rescate por anomalía `Isolation Forest`)
     se buscan EXCLUSIVAMENTE sobre `val.parquet` (26,303 flujos).
   - Una vez congelados los umbrales, abrimos por PRIMERA VEZ `test.parquet` (82,332 flujos inéditos)
     para medir cómo se comporta el sistema ante tráfico nuevo con cambio natural de distribución.
2. MÉTRICAS REALES DE CIBERSEGURIDAD (NO "ACCURACY" ENGAÑOSO):
   - Tasa de Falsos Positivos (FPR): % de conexiones sanas interrumpidas o alertadas por error.
   - Recall Global y Recall de Detección por cada una de las 9 Familias de Ataque
     (¿se nos escapó un Worm, Backdoor o Shellcode, aunque el clasificador lo llame Exploit?).
   - Valor agregado del Motor Dual: cuántos ataques reales rescata `Isolation Forest` cuando
     el modelo supervisado duda.
3. LATENCIA REAL EN HARDWARE EMPRESARIAL (Intel Core i7-1255U):
   - Medición en modo Micro-Batch (colector NetFlow/SIEM) en microsegundos/flujo y flujos/segundo.
   - Medición en modo Unitario (1 flujo individual en tiempo real) en milisegundos.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
MODELS_DIR = PROJECT_DIR / "models"
THRESHOLDS_PATH = MODELS_DIR / "soc_operating_thresholds.json"
REPORT_PATH = PROJECT_DIR / "notebooks" / "04_evaluacion_soc_paso5.md"


def compute_normalized_anomaly_score(
    raw_neg_scores: np.ndarray, offset: float, scale: float
) -> np.ndarray:
    """Mapeo logístico calibrado en Paso 4 de `-score_samples(X)` hacia [0.0, 1.0]."""
    z = np.clip((raw_neg_scores - offset) / max(scale, 1e-6), -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def find_threshold_for_max_fpr(
    y_true: np.ndarray, probs: np.ndarray, max_fpr: float
) -> tuple[float, float, float]:
    """
    Encuentra en `Validation` el umbral de probabilidad más sensible posible que respete
    `FPR <= max_fpr`. Devuelve (threshold, val_recall, val_fpr).
    """
    fpr, tpr, thresholds = roc_curve(y_true, probs)
    valid_idx = np.where(fpr <= max_fpr)[0]
    if len(valid_idx) == 0:
        best_i = 0
    else:
        best_i = int(valid_idx[-1])
    thr = float(np.clip(thresholds[best_i], 0.01, 0.9999))
    return thr, float(tpr[best_i]), float(fpr[best_i])


def evaluate_binary_operating_point(
    y_true: np.ndarray, pred_positive: np.ndarray
) -> dict[str, float | int]:
    """Calcula métricas operativas completas de un SOC dado un vector de decisiones binarias."""
    tn, fp, fn, tp = confusion_matrix(y_true, pred_positive).ravel()
    recall = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    precision = precision_score(y_true, pred_positive, zero_division=0)
    f1 = f1_score(y_true, pred_positive, zero_division=0)
    false_alarms_per_10k_normal = fpr * 10_000.0
    return {
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "recall_pct": round(float(recall * 100.0), 2),
        "fpr_pct": round(float(fpr * 100.0), 2),
        "precision_pct": round(float(precision * 100.0), 2),
        "f1_pct": round(float(f1 * 100.0), 2),
        "false_alarms_per_10k_normal": round(float(false_alarms_per_10k_normal), 1),
    }


def main() -> None:
    print("=" * 78)
    print("PASO 5 — EVALUACIÓN ESTILO SOC, UMBRALES ANTI-FATIGA Y EXAMEN EN TEST")
    print("=" * 78)

    # 1. Cargar metadatos, modelos entrenados en Paso 4 y particiones Val + Test (¡primera apertura de Test!)
    meta = json.loads((PROCESSED_DIR / "feature_metadata.json").read_text(encoding="utf-8"))
    iforest_bundle = joblib.load(MODELS_DIR / "isolation_forest_bundle.joblib")
    lgbm_bin_bundle = joblib.load(MODELS_DIR / "lgbm_binary_bundle.joblib")
    lgbm_multi_bundle = joblib.load(MODELS_DIR / "lgbm_multiclass_bundle.joblib")

    df_val = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    df_test = pd.read_parquet(PROCESSED_DIR / "test.parquet")

    lgbm_features: list[str] = meta["lgbm_features"]
    iforest_features: list[str] = meta["iforest_features"]
    cat_cols: list[str] = meta["categorical_columns"]
    target_bin: str = meta["target_binary"]
    target_multi: str = meta["target_multiclass"]
    attack_classes: list[str] = lgbm_multi_bundle["attack_classes"]

    for col in cat_cols:
        vocab = meta["categorical_encoders"][col]["vocab"]
        df_val[col] = pd.Categorical(df_val[col], categories=vocab, ordered=False)
        df_test[col] = pd.Categorical(df_test[col], categories=vocab, ordered=False)

    y_val = df_val[target_bin].to_numpy(dtype="int32")
    y_test = df_test[target_bin].to_numpy(dtype="int32")
    fam_test = df_test[target_multi].to_numpy()

    # =========================================================================
    # FASE A: CALIBRACIÓN DE UMBRALES EXCLUSIVAMENTE SOBRE VALIDATION
    # =========================================================================
    print("\n[1/4] Calibrando política de umbrales sobre Validation (26,303 flujos)...")
    lgbm_bin = lgbm_bin_bundle["model"]
    lgbm_multi = lgbm_multi_bundle["model"]
    scaler = iforest_bundle["scaler"]
    iforest = iforest_bundle["model"]
    cal = iforest_bundle["calibration"]

    val_probs = lgbm_bin.predict_proba(df_val[lgbm_features])[:, 1]
    val_if_raw = -iforest.score_samples(scaler.transform(df_val[iforest_features].to_numpy(dtype="float32")))
    val_anom = compute_normalized_anomaly_score(val_if_raw, cal["offset"], cal["scale"])

    # Definición de los 3 niveles operativos en Validation:
    # - CRITICAL: FPR <= 0.2% en Validation (bloqueo/respuesta inmediata)
    # - ALERT (Modo Estricto SOC): FPR <= 1.0% en Validation (alerta directa a consola SOC)
    # - SUSPICIOUS (Triaje / Escalado a Capa 2): FPR <= 3.0% en Val O anomalía extrema Zero-Day (>= p99.5 normal)
    thr_critical, val_rec_crit, val_fpr_crit = find_threshold_for_max_fpr(y_val, val_probs, max_fpr=0.002)
    thr_alert, val_rec_alert, val_fpr_alert = find_threshold_for_max_fpr(y_val, val_probs, max_fpr=0.010)
    thr_suspicious, val_rec_susp, val_fpr_susp = find_threshold_for_max_fpr(y_val, val_probs, max_fpr=0.030)

    # Umbral de rescate por anomalía pura (percentil 99.3 de flujos normales en Validation)
    thr_anom_rescue = float(np.percentile(val_anom[y_val == 0], 99.3))

    print(f"  -> Umbral CRITICAL   (meta FPR<=0.2% en Val): prob >= {thr_critical:.4f} (Val Recall={val_rec_crit*100:.2f}%, Val FPR={val_fpr_crit*100:.2f}%)")
    print(f"  -> Umbral ALERT SOC  (meta FPR<=1.0% en Val): prob >= {thr_alert:.4f} (Val Recall={val_rec_alert*100:.2f}%, Val FPR={val_fpr_alert*100:.2f}%)")
    print(f"  -> Umbral SUSPICIOUS (meta FPR<=3.0% en Val): prob >= {thr_suspicious:.4f} (Val Recall={val_rec_susp*100:.2f}%, Val FPR={val_fpr_susp*100:.2f}%)")
    print(f"  -> Umbral Rescate Zero-Day (IsolationForest): anomaly_score >= {thr_anom_rescue:.4f}")

    # =========================================================================
    # FASE B: EXAMEN CIEGO EN TEST.PARQUET + BENCHMARK DE LATENCIA EN CPU
    # =========================================================================
    print("\n[2/4] Abriendo por primera vez Test (82,332 flujos) y midiendo latencia real...")
    X_test_lgb = df_test[lgbm_features]
    X_test_if = df_test[iforest_features].to_numpy(dtype="float32")

    # Warm-up mínimo para estabilizar cachés de CPU
    _ = lgbm_bin.predict_proba(X_test_lgb.iloc[:64])[:, 1]
    _ = iforest.score_samples(scaler.transform(X_test_if[:64]))

    # Benchmark 1: Throughput en ráfaga (82,332 flujos completos a través del Motor Dual)
    t_batch_start = time.perf_counter()
    test_probs = lgbm_bin.predict_proba(X_test_lgb)[:, 1]
    test_if_raw = -iforest.score_samples(scaler.transform(X_test_if))
    test_anom = compute_normalized_anomaly_score(test_if_raw, cal["offset"], cal["scale"])
    # El especialista multiclase SOLO corre en cascada sobre los eventos no-BENIGN (¡optimización real!)
    candidate_mask = (test_probs >= thr_suspicious) | (test_anom >= thr_anom_rescue)
    test_multi_pred_idx = np.full(len(df_test), fill_value=attack_classes.index("Normal"), dtype="int32")
    if np.any(candidate_mask):
        test_multi_pred_idx[candidate_mask] = lgbm_multi.predict(X_test_lgb.loc[candidate_mask])
    batch_total_sec = time.perf_counter() - t_batch_start

    us_per_flow_batch = (batch_total_sec / len(df_test)) * 1_000_000.0
    flows_per_sec = len(df_test) / batch_total_sec

    # Benchmark 2: Latencia unitaria en línea (1 solo flujo aislado)
    single_row_lgb = X_test_lgb.iloc[[0]]
    single_row_if = X_test_if[[0]]
    single_latencies_ms: list[float] = []
    for _ in range(100):
        t_s = time.perf_counter()
        p_b = float(lgbm_bin.predict_proba(single_row_lgb)[0, 1])
        a_r = float(-iforest.score_samples(scaler.transform(single_row_if))[0])
        a_s = float(compute_normalized_anomaly_score(np.array([a_r]), cal["offset"], cal["scale"])[0])
        if p_b >= thr_suspicious or a_s >= thr_anom_rescue:
            _ = lgbm_multi.predict(single_row_lgb)
        single_latencies_ms.append((time.perf_counter() - t_s) * 1000.0)
    median_single_ms = float(np.median(single_latencies_ms))
    p95_single_ms = float(np.percentile(single_latencies_ms, 95))

    print(
        f"  -> Velocidad en ráfaga (82,332 flujos): {batch_total_sec:.2f} s totales | "
        f"{us_per_flow_batch:.1f} microsegundos/flujo ({flows_per_sec:,.0f} flujos/seg)"
    )
    print(
        f"  -> Latencia unitaria tiempo real (1 flujo): mediana = {median_single_ms:.2f} ms | p95 = {p95_single_ms:.2f} ms"
    )

    # =========================================================================
    # FASE C: COMPARATIVA DE POLÍTICAS EN TEST (INGENUA 0.50 VS CALIBRADAS SOC)
    # =========================================================================
    print("\n[3/4] Comparando desempeño en Test (82,332 flujos con cambio real de distribución)...")
    test_roc_auc = float(roc_auc_score(y_test, test_probs))
    test_pr_auc = float(average_precision_score(y_test, test_probs))
    test_if_auc = float(roc_auc_score(y_test, test_anom))

    # Comparación de 4 modos de decisión sobre Test:
    modes = {
        "1_Ingenuo_0.50": (test_probs >= 0.50).astype("int32"),
        "2_Dual_Triaje_SUSPICIOUS": candidate_mask.astype("int32"),
        "3_Estricto_ALERT_SOC": (test_probs >= thr_alert).astype("int32"),
        "4_Bloqueo_CRITICAL": (test_probs >= thr_critical).astype("int32"),
    }
    mode_metrics = {name: evaluate_binary_operating_point(y_test, preds) for name, preds in modes.items()}

    print(f"  -> Test ROC-AUC (LightGBM Binario) : {test_roc_auc:.4f} | PR-AUC: {test_pr_auc:.4f}")
    print(f"  -> Test ROC-AUC (Isolation Forest) : {test_if_auc:.4f} (Zero-Shot puro)")
    for m_name, m_val in mode_metrics.items():
        print(
            f"  [{m_name:<24}] Recall={m_val['recall_pct']:>6.2f}% | "
            f"FPR={m_val['fpr_pct']:>6.2f}% ({m_val['false_alarms_per_10k_normal']:>6.1f} falsas/10k) | "
            f"Precision={m_val['precision_pct']:>6.2f}% | F1={m_val['f1_pct']:>6.2f}%"
        )

    # ¿Cuántos ataques reales en Test rescató Isolation Forest cuando LightGBM estuvo debajo del umbral?
    rescued_by_iforest_vs_alert = int(
        np.sum((y_test == 1) & (test_probs < thr_alert) & (test_anom >= thr_anom_rescue))
    )
    rescued_by_iforest_vs_susp = int(
        np.sum((y_test == 1) & (test_probs < thr_suspicious) & (test_anom >= thr_anom_rescue))
    )
    print(
        f"  -> Ataques reales rescatados por Isolation Forest: "
        f"{rescued_by_iforest_vs_alert:,} frente a corte ALERT ({rescued_by_iforest_vs_susp:,} frente a SUSPICIOUS)"
    )

    # =========================================================================
    # FASE D: COBERTURA DE DETECCIÓN POR CADA UNA DE LAS 9 FAMILIAS EN TEST
    # =========================================================================
    print("\n[4/4] Cobertura de Detección por Familia de Ataque en Test (¿Se nos escapa alguno?)...")
    pred_family_names = np.array([attack_classes[i] for i in test_multi_pred_idx])
    family_breakdown: list[dict] = []

    for fam in attack_classes:
        if fam == "Normal":
            continue
        mask_f = fam_test == fam
        n_f = int(np.sum(mask_f))
        caught_triage = float(np.mean(candidate_mask[mask_f]) * 100.0)
        caught_strict = float(np.mean((test_probs[mask_f] >= thr_alert)) * 100.0)
        exact_family_acc = float(np.mean(pred_family_names[mask_f] == fam) * 100.0)
        top_pred_label = pd.Series(pred_family_names[mask_f]).value_counts().index[0]

        family_breakdown.append(
            {
                "family": fam,
                "test_flows": n_f,
                "caught_in_triage_pct": round(caught_triage, 2),
                "caught_in_strict_alert_pct": round(caught_strict, 2),
                "exact_family_match_pct": round(exact_family_acc, 2),
                "most_frequent_predicted_label": str(top_pred_label),
            }
        )
        print(
            f"  - {fam:<15} ({n_f:>6,} flujos): Detectado en Triaje={caught_triage:>6.2f}% | "
            f"En Alerta Estricta={caught_strict:>6.2f}% | Apellido exacto={exact_family_acc:>6.2f}% (principal: {top_pred_label})"
        )

    # Guardar configuración operativa oficial para el Paso 6 (Inferencia + SHAP + Contrato JSON)
    operating_config = {
        "calibrated_on": "val.parquet (26,303 flows)",
        "evaluated_blind_on": "test.parquet (82,332 flows)",
        "thresholds": {
            "prob_suspicious": round(thr_suspicious, 6),
            "prob_alert": round(thr_alert, 6),
            "prob_critical": round(thr_critical, 6),
            "anomaly_rescue_threshold": round(thr_anom_rescue, 6),
        },
        "escalation_services_for_layer2": ["http", "ftp", "ftp-data", "smtp", "irc", "pop3", "unknown"],
        "latency_benchmark_i7_1255U": {
            "batch_82k_total_seconds": round(batch_total_sec, 3),
            "microseconds_per_flow_batch": round(us_per_flow_batch, 2),
            "throughput_flows_per_second": round(flows_per_sec, 0),
            "single_flow_median_ms": round(median_single_ms, 3),
            "single_flow_p95_ms": round(p95_single_ms, 3),
        },
        "test_global_metrics": {
            "lgbm_binary_roc_auc": round(test_roc_auc, 4),
            "lgbm_binary_pr_auc": round(test_pr_auc, 4),
            "isolation_forest_zero_shot_roc_auc": round(test_if_auc, 4),
            "rescued_attacks_vs_alert": rescued_by_iforest_vs_alert,
            "rescued_attacks_vs_suspicious": rescued_by_iforest_vs_susp,
        },
        "operating_modes_test": mode_metrics,
        "per_family_test_coverage": family_breakdown,
    }
    THRESHOLDS_PATH.write_text(json.dumps(operating_config, indent=2, ensure_ascii=False), encoding="utf-8")

    # Generar reporte ejecutivo/técnico en Markdown
    md = [
        "# Evaluación Estilo SOC Real y Benchmark en `test.parquet` (Paso 5)\n",
        "## 1. Rendimiento y Latencia en tu CPU (Intel Core i7-1255U)\n",
        f"- **Modo Colector / Micro-Batch (`82,332` flujos completos):** `{batch_total_sec:.2f} s` en total -> **`{us_per_flow_batch:.1f} µs por flujo`** (**`{flows_per_sec:,.0f} conexiones/segundo`**).",
        f"- **Modo Tiempo Real Unitario (`1` conexión aislada):** Mediana de **`{median_single_ms:.2f} ms`** (`p95 = {p95_single_ms:.2f} ms`), cumpliendo holgadamente la meta de respuesta instantánea.",
        "- **Optimización en Cascada aplicada:** El clasificador pesado de 10 clases solo se ejecuta cuando el filtro rápido detecta sospecha, ahorrando cómputo en todo el tráfico benigno.\n",
        "## 2. Poder de Separación en Examen Ciego (`test.parquet` — `82,332` flujos nunca vistos)\n",
        f"- **LightGBM Guardián Binario:** `ROC-AUC = {test_roc_auc:.4f}` | `PR-AUC = {test_pr_auc:.4f}`",
        f"- **Isolation Forest (*Zero-Shot* sin supervisión):** `ROC-AUC = {test_if_auc:.4f}`",
        f"- **Complementariedad demostrada:** `Isolation Forest` rescató **`{rescued_by_iforest_vs_alert:,}` ataques reales** que quedaban por debajo del corte estricto `ALERT` (`{rescued_by_iforest_vs_susp:,}` incluso por debajo del corte `SUSPICIOUS`).\n",
        "## 3. Comparativa de Umbrales Operativos (Control de Fatiga de Alertas)\n",
        "*Nota importante de operación real:* Entre `Training` y `Testing` existe *Distribution Shift* real (cambia la proporción y perfil del tráfico de fondo entre sesiones de captura). Observa cómo al subir el umbral reducimos drásticamente las falsas alarmas:\n",
        "| Política / Nivel | Recall Ataques | Falsos Positivos (FPR) | Falsas Alarmas / 10k Sanos | Precisión | F1 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    labels_es = {
        "1_Ingenuo_0.50": "Corte Ingenuo (`p >= 0.50`)",
        "2_Dual_Triaje_SUSPICIOUS": f"Triaje Dual `SUSPICIOUS` (`p >= {thr_suspicious:.3f}` o Anomalía)",
        "3_Estricto_ALERT_SOC": f"Consola SOC `ALERT` (`p >= {thr_alert:.3f}`)",
        "4_Bloqueo_CRITICAL": f"Bloqueo Directo `CRITICAL` (`p >= {thr_critical:.3f}`)",
    }
    for k, m in mode_metrics.items():
        md.append(
            f"| {labels_es[k]} | `{m['recall_pct']:.2f}%` | **`{m['fpr_pct']:.2f}%`** | `{m['false_alarms_per_10k_normal']:.1f}` | `{m['precision_pct']:.2f}%` | `{m['f1_pct']:.2f}%` |"
        )

    md.extend(
        [
            "\n## 4. Cobertura de Detección por Familia de Ataque en `test.parquet`\n",
            "En un SOC la pregunta #1 es **¿detectamos la intrusión o pasó inadvertida?** y la #2 es **¿acertamos la familia exacta o una hermana (ej. `Exploits`)?**:\n",
            "| Familia Real | Flujos Test | Atrapados en Triaje (`SUSPICIOUS+`) | Atrapados en `ALERT` Estricto | Coincidencia Exacta de Familia | Etiqueta Principal Asignada |",
            "| :--- | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for row in family_breakdown:
        md.append(
            f"| `{row['family']}` | `{row['test_flows']:,}` | **`{row['caught_in_triage_pct']:.2f}%`** | `{row['caught_in_strict_alert_pct']:.2f}%` | `{row['exact_family_match_pct']:.2f}%` | `{row['most_frequent_predicted_label']}` |"
        )

    REPORT_PATH.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[UMBRALES GUARDADOS EN] {THRESHOLDS_PATH}")
    print(f"[REPORTE GUARDADO EN]   {REPORT_PATH}")


if __name__ == "__main__":
    main()
