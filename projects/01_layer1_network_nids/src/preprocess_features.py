"""
Paso 3 — Pipeline de Limpieza Anti-Leakage, Ingeniería de Variables de Red y Exportación Parquet.

Principios estrictos de ingeniería aplicados:
1. CERO DATA LEAKAGE:
   - Se elimina `id` (ordenado secuencialmente por bloques de captura).
   - Se separan `label` y `attack_cat` fuera del conjunto de variables predictoras.
   - Los diccionarios de categorías válidas y frecuencias se aprenden EXCLUSIVAMENTE sobre `Train`
     (después de separar `Validation`), nunca espiando `Val` ni `Test`.
2. SANEAMIENTO DE ARTEFACTOS REALES DE UNSW-NB15:
   - `is_ftp_login` trae valores corruptos (2 y 4); se normaliza a bandera binaria estricta {0, 1}.
   - `ct_ftp_cmd` se asegura como entero no negativo limpio.
   - `service = "-"` (53.7% del tráfico) se explicita como `"unknown"`.
   - Categorías raras (< 25 apariciones en Train) o nunca vistas en Val/Test (ej. `ACC`, `CLO` en `state`)
     se agrupan en `"other"` para evitar errores en producción y entrenar ese caso desde el origen.
   - `stcpb` y `dtcpb` (números de secuencia TCP aleatorios de 32 bits según RFC) se reemplazan por
     `tcp_seq_state` (0 = no TCP, 1 = half-open / unilateral, 2 = bidireccional), eliminando ruido puro.
3. INGENIERÍA DE VARIABLES DE CIBERSEGURIDAD DE RED (9 variables):
   - Ratios de asimetría de bytes y paquetes, tamaño real por paquete, compresión logarítmica de volumen,
     proporción de handshake TCP, intensidad de barrido de puertos, foco origen-destino y brecha de TTL.
4. PARTICIÓN PROFESIONAL (Train 85% / Val 15% estratificado por `attack_cat` + Test oficial intacto).
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
DOC_REPORT_PATH = PROJECT_DIR / "notebooks" / "02_ingenieria_variables_paso3.md"

RANDOM_SEED = 42
VAL_FRACTION = 0.15
MIN_CATEGORY_COUNT = 25

CATEGORICAL_COLS = ["proto", "service", "state"]
TARGET_BINARY = "label"
TARGET_MULTICLASS = "attack_cat"
DROPPED_COLS = ["id", "stcpb", "dtcpb"]


def stratified_train_val_split(
    df: pd.DataFrame, stratify_col: str, val_fraction: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Divide `df` en Train y Validation manteniendo exactamente la proporción de cada
    familia de ataque (`attack_cat`), incluso en clases escasas como Worms (130 casos).
    """
    rng = np.random.default_rng(seed)
    train_indices: list[np.ndarray] = []
    val_indices: list[np.ndarray] = []

    for _, group in df.groupby(stratify_col, sort=True):
        idx = group.index.to_numpy().copy()
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_fraction)))
        val_indices.append(idx[:n_val])
        train_indices.append(idx[n_val:])

    train_idx = np.concatenate(train_indices)
    val_idx = np.concatenate(val_indices)

    # Mezclamos el orden final para eliminar cualquier ordenamiento residual del CSV original
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    return (
        df.loc[train_idx].reset_index(drop=True),
        df.loc[val_idx].reset_index(drop=True),
    )


def clean_base_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Limpieza determinista fila a fila (sin usar estadísticas globales entre filas)."""
    out = df.copy()
    out.columns = [c.strip() for c in out.columns]

    # Normalización de etiquetas de texto
    out[TARGET_MULTICLASS] = out[TARGET_MULTICLASS].astype(str).str.strip()
    out[TARGET_BINARY] = out[TARGET_BINARY].astype("int8")

    # Limpieza de strings categóricos y comodín "-"
    for col in CATEGORICAL_COLS:
        cleaned = out[col].astype(str).str.strip().str.lower()
        cleaned = cleaned.replace({"-": "unknown", "": "unknown"})
        out[col] = cleaned

    # Corrección de artefacto real de UNSW-NB15: `is_ftp_login` con valores 2 o 4 -> {0, 1}
    out["is_ftp_login"] = (pd.to_numeric(out["is_ftp_login"], errors="coerce").fillna(0) >= 1).astype(
        "int8"
    )
    out["is_sm_ips_ports"] = (
        pd.to_numeric(out["is_sm_ips_ports"], errors="coerce").fillna(0) >= 1
    ).astype("int8")
    out["ct_ftp_cmd"] = (
        pd.to_numeric(out["ct_ftp_cmd"], errors="coerce").fillna(0).clip(lower=0).astype("int16")
    )

    return out


def engineer_network_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construye variables derivadas con significado físico en redes TCP/IP y detección SOC,
    y elimina columnas con riesgo de leakage o ruido aleatorio (`id`, `stcpb`, `dtcpb`).
    """
    out = df.copy()

    # 1. Estado físico de números de secuencia TCP (reemplaza el ruido aleatorio de 32 bits)
    #    0 = sin secuencia TCP (UDP/ARP/etc.), 1 = unilateral (half-open / SYN scan), 2 = bidireccional
    src_seq = (out["stcpb"] > 0).astype("int8")
    dst_seq = (out["dtcpb"] > 0).astype("int8")
    out["tcp_seq_state"] = (src_seq + dst_seq).astype("int8")

    # 2. Asimetría de volumen y paquetes (exfiltración, floods, escaneos sin respuesta)
    out["bytes_asymmetry_ratio"] = (out["sbytes"] / (out["dbytes"] + 1.0)).astype("float32")
    out["pkts_asymmetry_ratio"] = (out["spkts"] / (out["dpkts"] + 1.0)).astype("float32")

    # 3. Tamaño promedio real por paquete en origen y destino
    out["bytes_per_pkt_src"] = (out["sbytes"] / np.maximum(out["spkts"], 1)).astype("float32")
    out["bytes_per_pkt_dst"] = (out["dbytes"] / np.maximum(out["dpkts"], 1)).astype("float32")

    # 4. Escala logarítmica de volumen total y tasa (estabiliza Isolation Forest frente a leyes de potencia)
    out["total_bytes_log"] = np.log1p(out["sbytes"] + out["dbytes"]).astype("float32")
    out["rate_log"] = np.log1p(np.maximum(out["rate"], 0.0)).astype("float32")

    # 5. Proporción del tiempo de respuesta del servidor en el 3-Way Handshake TCP
    out["handshake_synack_ratio"] = (out["synack"] / (out["tcprtt"] + 1e-6)).clip(0.0, 1.5).astype(
        "float32"
    )

    # 6. Intensidad de barrido de puertos y concentración origen-destino en ventana reciente
    out["port_sweep_intensity"] = (
        out["ct_dst_sport_ltm"] / np.maximum(out["ct_src_ltm"], 1)
    ).astype("float32")
    out["target_focus_ratio"] = (
        out["ct_dst_src_ltm"] / np.maximum(out["ct_src_ltm"], 1)
    ).astype("float32")

    # 7. Brecha absoluta de TTL entre origen y destino (detecta inyección de paquetes / OS mismatch)
    out["ttl_gap"] = np.abs(out["sttl"] - out["dttl"]).astype("int16")

    # Eliminación estricta de `id` (leakage) y `stcpb`/`dtcpb` (ruido pseudoaleatorio ya resumido)
    cols_to_drop = [c for c in DROPPED_COLS if c in out.columns]
    out = out.drop(columns=cols_to_drop)

    return out


def fit_categorical_encoders(
    df_train: pd.DataFrame, min_count: int = MIN_CATEGORY_COUNT
) -> dict[str, dict]:
    """
    Aprende el vocabulario permitido y las frecuencias SOLO desde `df_train`.
    Cualquier categoría con menos de `min_count` muestras se agrupa en `"other"`,
    garantizando que `"other"` tenga ejemplos reales durante el entrenamiento.
    """
    encoders: dict[str, dict] = {}
    n_train = len(df_train)

    for col in CATEGORICAL_COLS:
        counts = df_train[col].value_counts()
        frequent_cats = sorted(counts[counts >= min_count].index.tolist())
        if "other" not in frequent_cats:
            vocab = frequent_cats + ["other"]
        else:
            vocab = frequent_cats

        # Recalculamos frecuencias ya con el agrupamiento en "other"
        mapped_train = df_train[col].where(df_train[col].isin(frequent_cats), other="other")
        freq_map = (mapped_train.value_counts() / n_train).round(6).to_dict()
        freq_map.setdefault("other", 0.0)

        encoders[col] = {
            "frequent_categories": frequent_cats,
            "vocab": vocab,
            "freq_map": freq_map,
        }

    return encoders


def apply_categorical_encoders(
    df: pd.DataFrame, encoders: dict[str, dict]
) -> pd.DataFrame:
    """
    Aplica el vocabulario aprendido en Train sobre cualquier partición (Train, Val, Test o Producción).
    - Mantiene la columna `Categorical` alineada para LightGBM.
    - Añade `<col>_freq` numérico continuo para modelos geométricos como Isolation Forest.
    """
    out = df.copy()
    for col, spec in encoders.items():
        frequent_set = set(spec["frequent_categories"])
        vocab = spec["vocab"]
        freq_map = spec["freq_map"]

        mapped = out[col].where(out[col].isin(frequent_set), other="other")
        out[f"{col}_freq"] = mapped.map(freq_map).fillna(freq_map["other"]).astype("float32")
        out[col] = pd.Categorical(mapped, categories=vocab, ordered=False)

    return out


def optimize_numeric_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Compacta float64 -> float32 e int64 -> int32 para acelerar entrenamiento y reducir uso de RAM."""
    out = df.copy()
    for col in out.columns:
        if col in CATEGORICAL_COLS or col in (TARGET_BINARY, TARGET_MULTICLASS):
            continue
        dt = out[col].dtype
        if dt == "float64":
            out[col] = out[col].astype("float32")
        elif dt == "int64":
            c_min, c_max = out[col].min(), out[col].max()
            if c_min >= -32768 and c_max <= 32767:
                out[col] = out[col].astype("int16")
            else:
                out[col] = out[col].astype("int32")
    return out


def validate_processed_split(name: str, df: pd.DataFrame, feature_cols: list[str]) -> None:
    """Verificación matemática rigurosa: cero nulos, cero infinitos y cero columnas prohibidas."""
    for forbidden in DROPPED_COLS:
        assert forbidden not in df.columns, f"[{name}] Columna prohibida presente: {forbidden}"
    for target in (TARGET_BINARY, TARGET_MULTICLASS):
        assert target not in feature_cols, f"[{name}] Target filtrándose en features: {target}"

    null_total = int(df[feature_cols].isna().sum().sum())
    assert null_total == 0, f"[{name}] Se encontraron {null_total} valores NaN en features."

    num_feats = [c for c in feature_cols if c not in CATEGORICAL_COLS]
    inf_total = int(np.isinf(df[num_feats].to_numpy(dtype="float64")).sum())
    assert inf_total == 0, f"[{name}] Se encontraron {inf_total} valores infinitos en features."


def main() -> None:
    t0 = time.perf_counter()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Paso 3: Limpieza Anti-Leakage + Feature Engineering de Red ===")
    raw_train = pd.read_csv(RAW_DIR / "UNSW_NB15_training-set.csv", encoding="utf-8-sig")
    raw_test = pd.read_csv(RAW_DIR / "UNSW_NB15_testing-set.csv", encoding="utf-8-sig")

    # 1. Limpieza fila a fila (sin mezclar información entre filas)
    clean_full_train = clean_base_columns(raw_train)
    clean_test = clean_base_columns(raw_test)

    # 2. División estratificada Train (85%) / Val (15%) ANTES de ajustar codificadores
    df_train, df_val = stratified_train_val_split(
        clean_full_train, stratify_col=TARGET_MULTICLASS, val_fraction=VAL_FRACTION, seed=RANDOM_SEED
    )
    df_test = clean_test.reset_index(drop=True)

    # 3. Ingeniería de variables de dominio TCP/IP y eliminación de `id`, `stcpb`, `dtcpb`
    df_train = engineer_network_features(df_train)
    df_val = engineer_network_features(df_val)
    df_test = engineer_network_features(df_test)

    # 4. Ajuste de vocabularios categóricos SOLO sobre Train y aplicación a los 3 conjuntos
    cat_encoders = fit_categorical_encoders(df_train, min_count=MIN_CATEGORY_COUNT)
    df_train = optimize_numeric_dtypes(apply_categorical_encoders(df_train, cat_encoders))
    df_val = optimize_numeric_dtypes(apply_categorical_encoders(df_val, cat_encoders))
    df_test = optimize_numeric_dtypes(apply_categorical_encoders(df_test, cat_encoders))

    # 5. Definición formal de conjuntos de variables para cada algoritmo del Paso 4
    all_feature_cols = [
        c for c in df_train.columns if c not in (TARGET_BINARY, TARGET_MULTICLASS)
    ]
    # LightGBM aprovecha las columnas Categorical nativas; omitimos `*_freq` para evitar redundancia
    freq_cols = [f"{c}_freq" for c in CATEGORICAL_COLS]
    lgbm_features = [c for c in all_feature_cols if c not in freq_cols]
    # Isolation Forest requiere matriz 100% numérica continua/discreta (usa `*_freq` en vez de strings)
    iforest_features = [c for c in all_feature_cols if c not in CATEGORICAL_COLS]

    # 6. Validación estricta de integridad matemática en las 3 particiones
    for split_name, split_df in [("Train", df_train), ("Val", df_val), ("Test", df_test)]:
        validate_processed_split(split_name, split_df, all_feature_cols)

    # 7. Exportación en formato Parquet comprimido + Metadatos reproducibles
    train_path = PROCESSED_DIR / "train.parquet"
    val_path = PROCESSED_DIR / "val.parquet"
    test_path = PROCESSED_DIR / "test.parquet"
    meta_path = PROCESSED_DIR / "feature_metadata.json"

    df_train.to_parquet(train_path, index=False, compression="snappy")
    df_val.to_parquet(val_path, index=False, compression="snappy")
    df_test.to_parquet(test_path, index=False, compression="snappy")

    attack_classes = sorted(df_train[TARGET_MULTICLASS].unique().tolist())
    engineered_cols = [
        "tcp_seq_state",
        "bytes_asymmetry_ratio",
        "pkts_asymmetry_ratio",
        "bytes_per_pkt_src",
        "bytes_per_pkt_dst",
        "total_bytes_log",
        "rate_log",
        "handshake_synack_ratio",
        "port_sweep_intensity",
        "target_focus_ratio",
        "ttl_gap",
    ]

    metadata = {
        "dataset": "UNSW-NB15",
        "random_seed": RANDOM_SEED,
        "val_fraction_from_training": VAL_FRACTION,
        "min_category_count": MIN_CATEGORY_COUNT,
        "row_counts": {
            "train": len(df_train),
            "train_normal_only": int((df_train[TARGET_BINARY] == 0).sum()),
            "val": len(df_val),
            "test": len(df_test),
        },
        "target_binary": TARGET_BINARY,
        "target_multiclass": TARGET_MULTICLASS,
        "attack_classes": attack_classes,
        "dropped_columns": {
            "id": "Eliminada por Data Leakage severo (bloques secuenciales de captura).",
            "stcpb": "Reemplazada por tcp_seq_state; número de secuencia TCP aleatorio de 32 bits.",
            "dtcpb": "Reemplazada por tcp_seq_state; número de secuencia TCP aleatorio de 32 bits.",
        },
        "categorical_columns": CATEGORICAL_COLS,
        "engineered_network_features": engineered_cols,
        "lgbm_features": lgbm_features,
        "iforest_features": iforest_features,
        "categorical_encoders": cat_encoders,
    }
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    # Medir velocidad de lectura desde Parquet vs CSV
    t_read = time.perf_counter()
    _ = pd.read_parquet(train_path)
    _ = pd.read_parquet(val_path)
    _ = pd.read_parquet(test_path)
    parquet_read_ms = (time.perf_counter() - t_read) * 1000

    total_disk_mb = sum(p.stat().st_size for p in [train_path, val_path, test_path]) / (1024 * 1024)
    elapsed_s = time.perf_counter() - t0

    print(f"Tiempo total del pipeline     : {elapsed_s:.2f} s")
    print(f"Partición Train guardada      : {len(df_train):>9,} filas ({metadata['row_counts']['train_normal_only']:,} normales puros para Isolation Forest)")
    print(f"Partición Val guardada        : {len(df_val):>9,} filas (calibración de umbrales FPR sin tocar Test)")
    print(f"Partición Test guardada       : {len(df_test):>9,} filas (examen final intacto)")
    print(f"Features para LightGBM        : {len(lgbm_features)} variables ({len(engineered_cols)} nuevas de ingeniería de red)")
    print(f"Features para IsolationForest : {len(iforest_features)} variables numéricas limpias")
    print(f"Tamaño total en disco Parquet : {total_disk_mb:.2f} MB (vs 45.47 MB en CSV crudo)")
    print(f"Lectura completa en Parquet   : {parquet_read_ms:.1f} ms")
    print("Validación anti-leakage, NaN e infinitos: SUPERADA AL 100%")

    # Generar documentación clara del catálogo de variables creadas
    doc_lines = [
        "# Ingeniería de Variables y Limpieza Anti-Leakage (Paso 3)\n",
        "## 1. Resumen de Particiones Generadas (`data/processed/`)\n",
        f"- **`train.parquet`:** `{len(df_train):,}` flujos (`{metadata['row_counts']['train_normal_only']:,}` flujos 100% Normales reservados para entrenar `Isolation Forest` + el total para `LightGBM`).",
        f"- **`val.parquet`:** `{len(df_val):,}` flujos estratificados por familia de ataque (para calibrar *early stopping* y umbral de Falsos Positivos sin tocar `Test`).",
        f"- **`test.parquet`:** `{len(df_test):,}` flujos (partición oficial intacta para evaluación final).",
        f"- **Compresión y velocidad:** De `45.47 MB` en CSV (`~1,365 ms` de lectura) bajó a **`{total_disk_mb:.2f} MB`** en Parquet (`{parquet_read_ms:.1f} ms` de lectura).\n",
        "## 2. Saneamiento y Prevención de Data Leakage\n",
        "| Columna / Caso | Acción Aplicada | Razón de Ciberseguridad / ML |",
        "| :--- | :--- | :--- |",
        "| `id` | **Eliminada** | Ordenada por bloques de captura; causaba fuga directa de la etiqueta. |",
        "| `stcpb`, `dtcpb` | **Reemplazadas por `tcp_seq_state`** | Los números de secuencia TCP iniciales de 32 bits son pseudoaleatorios por RFC; conservar su estado (`0`=no TCP, `1`=half-open, `2`=bidireccional) retiene toda la señal de seguridad sin memorizar ruido. |",
        "| `is_ftp_login` | **Normalizada a `{0, 1}`** | Corrección de valores espurios (`2` y `4`) presentes en los CSV originales. |",
        "| `service = '-'` | **Renombrada a `'unknown'`** | Representa puertos dinámicos o tráfico sin inspección DPI (53.7% de los flujos). |",
        f"| `proto`, `service`, `state` | **Vocabulario ajustado solo en `Train` (`>= {MIN_CATEGORY_COUNT}` casos -> `'other'`)** | Evita fallos cuando llegan estados o protocolos nuevos en `Test` (`ACC`, `CLO`) o en producción real. |\n",
        "## 3. Nuevas Variables de Dominio de Red (11 variables)\n",
        "| Variable | Fórmula / Lógica | Qué detecta en un SOC |",
        "| :--- | :--- | :--- |",
        "| `tcp_seq_state` | `(stcpb > 0) + (dtcpb > 0)` | Conexiones TCP a medio abrir (*SYN Scan* / *SYN Flood*) vs. sesiones completas. |",
        "| `bytes_asymmetry_ratio` | `sbytes / (dbytes + 1)` | Exfiltración de datos, *Exploits* o *Floods* con desbalance extremo de subida. |",
        "| `pkts_asymmetry_ratio` | `spkts / (dpkts + 1)` | Sondeos de puertos filtrados donde el origen envía paquetes sin recibir respuesta. |",
        "| `bytes_per_pkt_src` | `sbytes / max(spkts, 1)` | Paquetes mínimos vacíos (~44 B de reconocimiento) vs. carga pesada. |",
        "| `bytes_per_pkt_dst` | `dbytes / max(dpkts, 1)` | Tamaño medio real de respuesta del servidor. |",
        "| `total_bytes_log` | `log1p(sbytes + dbytes)` | Estabiliza colas pesadas de red para detección geométrica en `Isolation Forest`. |",
        "| `rate_log` | `log1p(max(rate, 0))` | Escala logarítmica de bits/segundo para distinguir ráfagas de alta velocidad. |",
        "| `handshake_synack_ratio` | `synack / (tcprtt + 1e-6)` | Anomalías de tiempos de respuesta en el *3-Way Handshake* TCP. |",
        "| `port_sweep_intensity` | `ct_dst_sport_ltm / max(ct_src_ltm, 1)` | Barridos rápidos de puertos por una misma IP origen (*Reconnaissance*). |",
        "| `target_focus_ratio` | `ct_dst_src_ltm / max(ct_src_ltm, 1)` | Martilleo repetitivo hacia un único destino (*DoS* / Fuerza Bruta / *Fuzzers*). |",
        "| `ttl_gap` | `abs(sttl - dttl)` | Discrepancias fuertes de *Time-To-Live* típicas de herramientas de inyección de paquetes. |",
    ]
    DOC_REPORT_PATH.write_text("\n".join(doc_lines) + "\n", encoding="utf-8")
    print(f"[DOCUMENTACIÓN GUARDADA] {DOC_REPORT_PATH}")


if __name__ == "__main__":
    main()
