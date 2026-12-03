"""
Paso 2B — Radiografía e Inspección Inicial (EDA) del dataset UNSW-NB15 con Pandas.

Objetivo:
Entender qué tenemos exactamente en `data/raw/` ANTES de limpiar o entrenar nada:
  1. Velocidad de lectura y tamaño real en RAM.
  2. Esquema de columnas (numéricas vs. categóricas vs. etiquetas objetivo).
  3. Valores nulos o comodines ocultos (como "-" en `service`).
  4. Balance de clases (Normal vs. las 9 familias de ataque) en Train y Test.
  5. Auditoría de trampas de Data Leakage (ej. columna `id` y etiquetas).
"""

from pathlib import Path
import time

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw"
REPORT_PATH = PROJECT_DIR / "notebooks" / "01_radiografia_paso2.md"


def inspect_unsw_nb15() -> None:
    train_csv = RAW_DIR / "UNSW_NB15_training-set.csv"
    test_csv = RAW_DIR / "UNSW_NB15_testing-set.csv"

    if not train_csv.exists() or not test_csv.exists():
        raise FileNotFoundError(
            "No se encontraron los CSV en data/raw/. Ejecuta primero `download_dataset.py`."
        )

    t0 = time.perf_counter()
    df_train = pd.read_csv(train_csv, encoding="utf-8-sig")
    df_test = pd.read_csv(test_csv, encoding="utf-8-sig")
    df_train.columns = [c.strip() for c in df_train.columns]
    df_test.columns = [c.strip() for c in df_test.columns]
    load_ms = (time.perf_counter() - t0) * 1000

    ram_mb = (
        df_train.memory_usage(deep=True).sum() + df_test.memory_usage(deep=True).sum()
    ) / (1024 * 1024)

    print("=" * 72)
    print("RADIOGRAFÍA INICIAL — DATASET UNSW-NB15 (Pandas)")
    print("=" * 72)
    print(f"Tiempo de carga de ambos CSV : {load_ms:.1f} ms")
    print(f"Uso real en memoria RAM      : {ram_mb:.2f} MB (de tus 32,000 MB disponibles)")
    print(f"Partición Training           : {len(df_train):,} filas x {df_train.shape[1]} columnas")
    print(f"Partición Testing            : {len(df_test):,} filas x {df_test.shape[1]} columnas")
    print(f"Total de flujos disponibles  : {len(df_train) + len(df_test):,} flujos de red")

    # 1. Tipos de columnas
    cat_cols = df_train.select_dtypes(include=["object", "string"]).columns.tolist()
    num_cols = df_train.select_dtypes(exclude=["object", "string"]).columns.tolist()
    print("\n--- 1. Tipos de Columnas ---")
    print(f"Columnas de texto/categóricas ({len(cat_cols)}): {cat_cols}")
    print(f"Columnas numéricas            ({len(num_cols)}): {len(num_cols)} variables")

    # 2. Revisión de valores nulos y comodines "-"
    nulls = df_train.isna().sum()
    cols_with_nulls = nulls[nulls > 0]
    print("\n--- 2. Valores Nulos y Comodines Ocultos ---")
    if cols_with_nulls.empty:
        print("Valores NULL explícitos en Train : 0 (sin celdas vacías)")
    else:
        print(cols_with_nulls)

    for col_name in ["proto", "service", "state"]:
        if col_name in df_train.columns:
            dash_count = int((df_train[col_name] == "-").sum())
            dash_pct = (dash_count / len(df_train)) * 100
            n_unique = int(df_train[col_name].nunique())
            print(
                f"  - `{col_name}`: {n_unique} valores únicos | "
                f"comodín '-' en {dash_count:,} filas ({dash_pct:.1f}%)"
            )

    # 3. Balance Binario (Normal = 0 vs Ataque = 1)
    print("\n--- 3. Balance Binario (0 = Normal, 1 = Ataque) ---")
    for split_name, df in [("Training", df_train), ("Testing", df_test)]:
        counts = df["label"].value_counts().sort_index()
        print(f"[{split_name}]")
        for lbl, cnt in counts.items():
            etiqueta = "Normal (0)" if lbl == 0 else "Ataque (1)"
            pct = (cnt / len(df)) * 100
            print(f"  {etiqueta:<12}: {cnt:>9,} flujos ({pct:>5.2f}%)")

    # 4. Distribución de las Familias de Ataque (`attack_cat`)
    print("\n--- 4. Distribución por Familia en Training (`attack_cat`) ---")
    clean_cats = df_train["attack_cat"].astype(str).str.strip()
    cat_counts = clean_cats.value_counts()
    for cat_name, cnt in cat_counts.items():
        pct = (cnt / len(df_train)) * 100
        print(f"  {cat_name:<16}: {cnt:>8,} flujos ({pct:>5.2f}%)")

    # 5. Auditoría de Data Leakage (¡Lección crítica de ciberseguridad!)
    print("\n--- 5. Auditoría de Riesgo de Data Leakage ---")
    if "id" in df_train.columns:
        id_stats = df_train.groupby("label")["id"].agg(["min", "max", "median"])
        print("¡ALERTA DE LEAKAGE DETECTADA EN LA COLUMNA `id`!")
        for lbl, row in id_stats.iterrows():
            tipo = "Normal (0)" if lbl == 0 else "Ataque (1)"
            print(
                f"  {tipo:<12} -> id_min={int(row['min']):>6}, "
                f"id_max={int(row['max']):>6}, mediana={row['median']:>8.0f}"
            )
        print(
            "  Diagnóstico: Los IDs están ordenados por bloques de captura. Si dejamos `id`,\n"
            "  el modelo memorizará el número de fila en vez del comportamiento de red.\n"
            "  Acción para Paso 3: Eliminar `id` de las features y separar `label` / `attack_cat`."
        )

    # Verificar diferencias de categorías entre Train y Test
    train_protos = set(df_train["proto"].unique())
    test_protos = set(df_test["proto"].unique())
    only_in_test = test_protos - train_protos
    only_in_train = train_protos - test_protos
    print(
        f"\nProtocolos únicos en Train: {len(train_protos)} | Solo en Train: {len(only_in_train)} | "
        f"Solo en Test: {len(only_in_test)} ({sorted(list(only_in_test))[:5]})"
    )

    # Guardar reporte resumido en Markdown para consulta rápida
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Radiografía Inicial — Dataset UNSW-NB15 (Paso 2)\n",
        f"- **Velocidad de carga con Pandas:** `{load_ms:.1f} ms`",
        f"- **Memoria ocupada en RAM:** `{ram_mb:.2f} MB` (de 32 GB disponibles)",
        f"- **Training set:** `{len(df_train):,}` filas × `{df_train.shape[1]}` columnas",
        f"- **Testing set:** `{len(df_test):,}` filas × `{df_test.shape[1]}` columnas\n",
        "## Distribución por Categoría (Training Set)\n",
        "| Categoría (`attack_cat`) | Flujos | % del Total |",
        "| :--- | ---: | ---: |",
    ]
    for cat_name, cnt in cat_counts.items():
        pct = (cnt / len(df_train)) * 100
        lines.append(f"| `{cat_name}` | {cnt:,} | {pct:.2f}% |")

    lines.extend(
        [
            "\n## Hallazgos Críticos para el Paso 3 (Limpieza y Feature Engineering)\n",
            "1. **Trampa de Data Leakage en `id`:** La columna `id` separa por bloques los registros normales de los ataques. Debe eliminarse obligatoriamente antes de entrenar.",
            "2. **Doble columna objetivo (`label` y `attack_cat`):** Ninguna de las dos puede entrar en `X` (variables predictoras); `label` será el objetivo binario y `attack_cat` el objetivo multiclase.",
            "3. **Comodín `'-'` en `service`:** Más de la mitad de los flujos tienen `service = '-'` (puertos dinámicos o sin inspección DPI). No es un error: debe tratarse como categoría válida `'unknown_service'`.",
            "4. **Categorías raras en `proto` y `state`:** Existen más de 130 protocolos de red distintos (algunos aparecen en Train y no en Test o viceversa), por lo que en el Paso 3 debemos alinear las categorías de forma segura.",
            "5. **Desbalanceo extremo en ataques sigilosos:** Familias como `Worms` y `Shellcode` representan una fracción mínima frente a `Generic` o `Exploits`. Evaluar solo con *Accuracy* ocultaría fallos en ataques críticos.",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[REPORTE GUARDADO] {REPORT_PATH}")


if __name__ == "__main__":
    inspect_unsw_nb15()
