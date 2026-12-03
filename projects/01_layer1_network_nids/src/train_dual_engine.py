"""
Paso 4 — Entrenamiento del Motor Dual de Detección de Intrusiones de Red (Capa 1).

Arquitectura entrenada (100% libre de fugas desde `test.parquet`, que permanece intacto):
  1. Modelo 1A (`Isolation Forest` + `RobustScaler` - No Supervisado):
     - Entrenado EXCLUSIVAMENTE con los 47,600 flujos Normales (`label == 0`) de `train.parquet`.
     - Calibra una transformación logística suave sobre los flujos normales de `val.parquet`
       para emitir `anomaly_score` en [0.0, 1.0] compatible con `Layer1NetworkResult`.
  2. Modelo 1B-Binario (`LightGBM` Guardián Binario):
     - Entrenado sobre los 149,038 flujos de `train.parquet` con `early_stopping` en `val.parquet`.
     - Estima la probabilidad limpia `P(ataque)` para controlar la Tasa de Falsos Positivos (FPR).
  3. Modelo 1B-Multiclase (`LightGBM` Especialista de Familias):
     - Clasifica entre `Normal` y las 9 familias de ataque usando pesos temperados (`sqrt` inverso)
       para dar visibilidad a ataques sigilosos escasos (`Worms`, `Shellcode`, `Backdoor`) sin sobreajustar.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import RobustScaler

PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
MODELS_DIR = PROJECT_DIR / "models"
REPORT_PATH = PROJECT_DIR / "notebooks" / "03_entrenamiento_motor_dual_paso4.md"

RANDOM_SEED = 42


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def compute_normalized_anomaly_score(
    raw_neg_scores: np.ndarray, offset: float, scale: float
) -> np.ndarray:
    """Convierte `-score_samples(X)` a probabilidad/puntaje suave en [0.0, 1.0]."""
    z = np.clip((raw_neg_scores - offset) / max(scale, 1e-6), -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def compute_tempered_class_weights(y_int: np.ndarray, n_classes: int) -> tuple[np.ndarray, dict[int, float]]:
    """
    Calcula pesos por clase usando raíz cuadrada inversa respecto a la mediana de muestras.
    Evita que clases diminutas (Worms = 110 filas) tengan pesos extremos de 400x que degraden la precisión,
    dándoles un impulso controlado (~9x) suficiente para que los árboles aprendan sus firmas.
    """
    counts = np.bincount(y_int, minlength=n_classes).astype("float64")
    median_count = float(np.median(counts))
    raw_weights = np.sqrt(median_count / np.maximum(counts, 1.0))
    clipped_weights = np.clip(raw_weights, 0.75, 10.0)
    weight_map = {cls_idx: round(float(clipped_weights[cls_idx]), 4) for cls_idx in range(n_classes)}
    sample_weights = clipped_weights[y_int]
    return sample_weights, weight_map


def main() -> None:
    t_total = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("PASO 4 — ENTRENAMIENTO DEL MOTOR DUAL DE RED (i7-1255U + 32 GB RAM)")
    print("=" * 76)

    # 1. Carga estrictamente de Train y Val (Test permanece cerrado bajo llave para el Paso 5)
    meta = json.loads((PROCESSED_DIR / "feature_metadata.json").read_text(encoding="utf-8"))
    df_train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    df_val = pd.read_parquet(PROCESSED_DIR / "val.parquet")

    lgbm_features: list[str] = meta["lgbm_features"]
    iforest_features: list[str] = meta["iforest_features"]
    cat_cols: list[str] = meta["categorical_columns"]
    engineered_set = set(meta["engineered_network_features"])
    target_bin: str = meta["target_binary"]
    target_multi: str = meta["target_multiclass"]
    attack_classes: list[str] = meta["attack_classes"]
    class_to_idx = {name: i for i, name in enumerate(attack_classes)}

    # Asegurar dtype category exacto en columnas categóricas para LightGBM
    for col in cat_cols:
        vocab = meta["categorical_encoders"][col]["vocab"]
        df_train[col] = pd.Categorical(df_train[col], categories=vocab, ordered=False)
        df_val[col] = pd.Categorical(df_val[col], categories=vocab, ordered=False)

    y_train_bin = df_train[target_bin].to_numpy(dtype="int32")
    y_val_bin = df_val[target_bin].to_numpy(dtype="int32")
    y_train_multi = df_train[target_multi].map(class_to_idx).to_numpy(dtype="int32")
    y_val_multi = df_val[target_multi].map(class_to_idx).to_numpy(dtype="int32")

    # =========================================================================
    # MODELO 1A: ISOLATION FOREST (NO SUPERVISADO — SOLO TRÁFICO NORMAL)
    # =========================================================================
    print("\n[1/3] Entrenando Modelo 1A: Isolation Forest (100% No Supervisado)...")
    t0 = time.perf_counter()

    normal_mask_train = y_train_bin == 0
    X_train_norm_if = df_train.loc[normal_mask_train, iforest_features].to_numpy(dtype="float32")
    X_val_if = df_val[iforest_features].to_numpy(dtype="float32")

    scaler = RobustScaler(quantile_range=(10.0, 90.0))
    X_train_norm_scaled = scaler.fit_transform(X_train_norm_if)
    X_val_scaled = scaler.transform(X_val_if)

    iforest = IsolationForest(
        n_estimators=300,
        max_samples=2048,
        contamination="auto",
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    iforest.fit(X_train_norm_scaled)
    iforest_train_sec = time.perf_counter() - t0

    # Calibración monotónica en [0, 1] usando SOLO los flujos normales de Validación
    raw_val_neg = -iforest.score_samples(X_val_scaled)
    raw_val_norm_only = raw_val_neg[y_val_bin == 0]
    p50_norm = float(np.percentile(raw_val_norm_only, 50.0))
    p99_norm = float(np.percentile(raw_val_norm_only, 99.0))
    scale = (p99_norm - p50_norm) / (_logit(0.75) - _logit(0.15))
    offset = p50_norm - _logit(0.15) * scale

    val_anomaly_scores = compute_normalized_anomaly_score(raw_val_neg, offset=offset, scale=scale)
    iforest_val_auc = float(roc_auc_score(y_val_bin, val_anomaly_scores))

    # ¿Qué familias de ataque detecta mejor Isolation Forest sin haber visto jamás un ataque?
    iforest_family_aucs: dict[str, float] = {}
    norm_scores_val = val_anomaly_scores[y_val_bin == 0]
    for fam in attack_classes:
        if fam == "Normal":
            continue
        fam_scores = val_anomaly_scores[df_val[target_multi].to_numpy() == fam]
        y_pair = np.concatenate([np.zeros(len(norm_scores_val)), np.ones(len(fam_scores))])
        s_pair = np.concatenate([norm_scores_val, fam_scores])
        iforest_family_aucs[fam] = round(float(roc_auc_score(y_pair, s_pair)), 4)

    print(
        f"  -> Entrenado en {iforest_train_sec:.2f} s con {len(X_train_norm_if):,} flujos Normales (0 ataques vistos)."
    )
    print(f"  -> Zero-Shot ROC-AUC global en Validación : {iforest_val_auc:.4f}")
    top_if_fams = sorted(iforest_family_aucs.items(), key=lambda x: x[1], reverse=True)[:4]
    print(f"  -> Familias más anómalas detectadas sin supervisión: {top_if_fams}")

    iforest_bundle = {
        "scaler": scaler,
        "model": iforest,
        "feature_names": iforest_features,
        "calibration": {
            "offset": offset,
            "scale": scale,
            "p50_normal": p50_norm,
            "p99_normal": p99_norm,
        },
    }
    joblib.dump(iforest_bundle, MODELS_DIR / "isolation_forest_bundle.joblib", compress=3)

    # =========================================================================
    # MODELO 1B-1: LIGHTGBM GUARDIÁN BINARIO (NORMAL VS ATAQUE)
    # =========================================================================
    print("\n[2/3] Entrenando Modelo 1B-Binario: LightGBM Guardián (Normal vs Ataque)...")
    t0 = time.perf_counter()

    X_train_lgb = df_train[lgbm_features]
    X_val_lgb = df_val[lgbm_features]

    lgbm_bin = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=1500,
        learning_rate=0.04,
        num_leaves=63,
        min_child_samples=40,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=1.0,
        force_col_wise=True,
        n_jobs=-1,
        random_state=RANDOM_SEED,
        verbose=-1,
    )
    lgbm_bin.fit(
        X_train_lgb,
        y_train_bin,
        eval_set=[(X_val_lgb, y_val_bin)],
        eval_metric=["auc", "binary_logloss"],
        callbacks=[lgb.early_stopping(stopping_rounds=60, verbose=False)],
    )
    lgbm_bin_sec = time.perf_counter() - t0

    val_prob_attack = lgbm_bin.predict_proba(X_val_lgb)[:, 1]
    bin_val_roc_auc = float(roc_auc_score(y_val_bin, val_prob_attack))
    bin_val_pr_auc = float(average_precision_score(y_val_bin, val_prob_attack))

    pred_val_050 = (val_prob_attack >= 0.50).astype("int32")
    tn, fp, fn, tp = confusion_matrix(y_val_bin, pred_val_050).ravel()
    val_recall_050 = tp / (tp + fn)
    val_fpr_050 = fp / (fp + tn)

    print(
        f"  -> Entrenado en {lgbm_bin_sec:.2f} s | Mejor iteración: {lgbm_bin.best_iteration_} árboles"
    )
    print(
        f"  -> Validación ROC-AUC: {bin_val_roc_auc:.4f} | PR-AUC: {bin_val_pr_auc:.4f}"
    )
    print(
        f"  -> Con umbral estándar 0.50 en Val: Recall={val_recall_050*100:.2f}% | "
        f"FPR={val_fpr_050*100:.2f}% (se optimizará en Paso 5)"
    )

    lgbm_bin_bundle = {
        "model": lgbm_bin,
        "feature_names": lgbm_features,
        "categorical_columns": cat_cols,
        "best_iteration": int(lgbm_bin.best_iteration_),
    }
    joblib.dump(lgbm_bin_bundle, MODELS_DIR / "lgbm_binary_bundle.joblib", compress=3)

    # =========================================================================
    # MODELO 1B-2: LIGHTGBM ESPECIALISTA MULTICLASE (10 CLASES CON PESOS TEMPERADOS)
    # =========================================================================
    print("\n[3/3] Entrenando Modelo 1B-Multiclase: Especialista de las 9 Familias + Normal...")
    t0 = time.perf_counter()

    sample_weights_train, class_weight_map = compute_tempered_class_weights(
        y_train_multi, n_classes=len(attack_classes)
    )

    lgbm_multi = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(attack_classes),
        n_estimators=1200,
        learning_rate=0.04,
        num_leaves=63,
        min_child_samples=25,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=1.0,
        force_col_wise=True,
        n_jobs=-1,
        random_state=RANDOM_SEED,
        verbose=-1,
    )
    lgbm_multi.fit(
        X_train_lgb,
        y_train_multi,
        sample_weight=sample_weights_train,
        eval_set=[(X_val_lgb, y_val_multi)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    lgbm_multi_sec = time.perf_counter() - t0

    val_pred_multi = lgbm_multi.predict(X_val_lgb)
    multi_macro_f1 = float(f1_score(y_val_multi, val_pred_multi, average="macro"))
    multi_weighted_f1 = float(f1_score(y_val_multi, val_pred_multi, average="weighted"))
    per_class_recall = recall_score(y_val_multi, val_pred_multi, average=None)

    family_recalls_val = {
        attack_classes[i]: round(float(per_class_recall[i]), 4)
        for i in range(len(attack_classes))
    }

    print(
        f"  -> Entrenado en {lgbm_multi_sec:.2f} s | Mejor iteración: {lgbm_multi.best_iteration_} árboles"
    )
    print(
        f"  -> Validación Weighted-F1: {multi_weighted_f1:.4f} | Macro-F1 (10 clases): {multi_macro_f1:.4f}"
    )
    print("  -> Recall en Validación por familia:")
    for fam_name, rec in family_recalls_val.items():
        w_used = class_weight_map[class_to_idx[fam_name]]
        print(f"       {fam_name:<16}: Recall = {rec*100:>6.2f}%  (peso entrenamiento: {w_used:.2f}x)")

    lgbm_multi_bundle = {
        "model": lgbm_multi,
        "feature_names": lgbm_features,
        "categorical_columns": cat_cols,
        "attack_classes": attack_classes,
        "class_weight_map": {attack_classes[k]: v for k, v in class_weight_map.items()},
        "best_iteration": int(lgbm_multi.best_iteration_),
    }
    joblib.dump(lgbm_multi_bundle, MODELS_DIR / "lgbm_multiclass_bundle.joblib", compress=3)

    # =========================================================================
    # IMPORTANCIA DE VARIABLES (GAIN) — ¿FUNCIONÓ NUESTRO FEATURE ENGINEERING?
    # =========================================================================
    booster = lgbm_bin.booster_
    gains = booster.feature_importance(importance_type="gain")
    total_gain = float(np.sum(gains))
    imp_df = (
        pd.DataFrame(
            {
                "feature": lgbm_features,
                "gain_pct": (gains / max(total_gain, 1e-9)) * 100.0,
                "is_engineered_paso3": [f in engineered_set for f in lgbm_features],
            }
        )
        .sort_values("gain_pct", ascending=False)
        .reset_index(drop=True)
    )

    print("\n--- Top 12 Variables que más aportan a detectar ataques (Gain %) ---")
    for rank, row in imp_df.head(12).iterrows():
        tag = " [NUEVA - Paso 3]" if row["is_engineered_paso3"] else ""
        print(f"  {rank+1:>2}. {row['feature']:<24}: {row['gain_pct']:>6.2f}%{tag}")

    # Guardar resumen JSON y reporte Markdown del Paso 4
    total_sec = time.perf_counter() - t_total
    models_disk_mb = sum(p.stat().st_size for p in MODELS_DIR.glob("*.joblib")) / (1024 * 1024)

    summary = {
        "total_pipeline_seconds": round(total_sec, 2),
        "models_total_disk_mb": round(models_disk_mb, 2),
        "test_set_touched": False,
        "isolation_forest": {
            "train_normal_rows": int(len(X_train_norm_if)),
            "train_seconds": round(iforest_train_sec, 2),
            "val_zero_shot_roc_auc": round(iforest_val_auc, 4),
            "val_family_zero_shot_auc": iforest_family_aucs,
        },
        "lgbm_binary": {
            "train_rows": int(len(X_train_lgb)),
            "train_seconds": round(lgbm_bin_sec, 2),
            "best_iteration": int(lgbm_bin.best_iteration_),
            "val_roc_auc": round(bin_val_roc_auc, 4),
            "val_pr_auc": round(bin_val_pr_auc, 4),
            "val_recall_at_050": round(float(val_recall_050), 4),
            "val_fpr_at_050": round(float(val_fpr_050), 4),
        },
        "lgbm_multiclass": {
            "train_seconds": round(lgbm_multi_sec, 2),
            "best_iteration": int(lgbm_multi.best_iteration_),
            "val_weighted_f1": round(multi_weighted_f1, 4),
            "val_macro_f1": round(multi_macro_f1, 4),
            "val_per_family_recall": family_recalls_val,
        },
        "top_15_features_gain_pct": imp_df.head(15).to_dict(orient="records"),
    }
    (MODELS_DIR / "training_summary_paso4.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md_lines = [
        "# Entrenamiento del Motor Dual de Red (Paso 4)\n",
        f"- **Tiempo total de entrenamiento (3 modelos):** `{total_sec:.2f} s` en CPU Intel Core i7-1255U",
        f"- **Peso total de los modelos en disco (`models/`):** `{models_disk_mb:.2f} MB`",
        "- **Integridad experimental:** `test.parquet` **NO fue abierto** (`test_set_touched = False`). Todas las métricas aquí corresponden al juez intermedio `val.parquet` (`26,303` flujos).\n",
        "## 1. Modelo 1A — `Isolation Forest` (Cazador No Supervisado de *Zero-Days*)\n",
        f"- Entrenado en `{iforest_train_sec:.2f} s` viendo **únicamente `{len(X_train_norm_if):,}` flujos Normales** (`0` ataques durante el entrenamiento).",
        f"- **ROC-AUC *Zero-Shot* en Validación:** **`{iforest_val_auc:.4f}`** (capacidad real de distinguir anomalías sin haber visto jamás un ataque).",
        "- **Familias mejor detectadas sin supervisión (AUC vs. Normal):**",
    ]
    for fam, auc_val in sorted(iforest_family_aucs.items(), key=lambda x: x[1], reverse=True):
        md_lines.append(f"  - `{fam}`: `{auc_val:.4f}`")

    md_lines.extend(
        [
            "\n## 2. Modelo 1B-Binario — `LightGBM` Guardián (*Normal vs. Ataque*)\n",
            f"- Entrenado en `{lgbm_bin_sec:.2f} s` (frenado óptimo por *early stopping* en `{lgbm_bin.best_iteration_}` árboles).",
            f"- **ROC-AUC en Validación:** **`{bin_val_roc_auc:.4f}`** | **PR-AUC:** **`{bin_val_pr_auc:.4f}`**",
            f"- Con corte ingenuo `0.50`: Recall = `{val_recall_050*100:.2f}%`, FPR = `{val_fpr_050*100:.2f}%` *(en el Paso 5 calibraremos el umbral óptimo para reducir drásticamente los falsos positivos)*.\n",
            "## 3. Modelo 1B-Multiclase — `LightGBM` Especialista de Familias (Pesos Temperados)\n",
            f"- Entrenado en `{lgbm_multi_sec:.2f} s` (`{lgbm_multi.best_iteration_}` árboles) | **Weighted-F1:** `{multi_weighted_f1:.4f}` | **Macro-F1:** `{multi_macro_f1:.4f}`\n",
            "| Clase / Familia | Peso Aplicado | Recall en Validación |",
            "| :--- | ---: | ---: |",
        ]
    )
    for fam_name, rec in family_recalls_val.items():
        w_used = class_weight_map[class_to_idx[fam_name]]
        md_lines.append(f"| `{fam_name}` | `{w_used:.2f}x` | `{rec*100:.2f}%` |")

    md_lines.extend(
        [
            "\n## 4. Top 12 Variables Más Importantes (Ganancia de Información en `LightGBM`)\n",
            "| # | Variable | Gain (%) | Origen |",
            "| ---: | :--- | ---: | :--- |",
        ]
    )
    for rank, row in imp_df.head(12).iterrows():
        origin = "**Ingeniería Paso 3**" if row["is_engineered_paso3"] else "UNSW-NB15 Base"
        md_lines.append(
            f"| {rank+1} | `{row['feature']}` | `{row['gain_pct']:.2f}%` | {origin} |"
        )

    REPORT_PATH.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[MODELOS GUARDADOS EN] {MODELS_DIR} ({models_disk_mb:.2f} MB)")
    print(f"[REPORTE GUARDADO EN]  {REPORT_PATH}")


if __name__ == "__main__":
    main()
