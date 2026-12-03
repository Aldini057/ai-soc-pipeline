# Radiografía Inicial — Dataset UNSW-NB15 (Paso 2)

- **Velocidad de carga con Pandas:** `1365.7 ms`
- **Memoria ocupada en RAM:** `132.53 MB` (de 32 GB disponibles)
- **Training set:** `175,341` filas × `45` columnas
- **Testing set:** `82,332` filas × `45` columnas

## Distribución por Categoría (Training Set)

| Categoría (`attack_cat`) | Flujos | % del Total |
| :--- | ---: | ---: |
| `Normal` | 56,000 | 31.94% |
| `Generic` | 40,000 | 22.81% |
| `Exploits` | 33,393 | 19.04% |
| `Fuzzers` | 18,184 | 10.37% |
| `DoS` | 12,264 | 6.99% |
| `Reconnaissance` | 10,491 | 5.98% |
| `Analysis` | 2,000 | 1.14% |
| `Backdoor` | 1,746 | 1.00% |
| `Shellcode` | 1,133 | 0.65% |
| `Worms` | 130 | 0.07% |

## Hallazgos Críticos para el Paso 3 (Limpieza y Feature Engineering)

1. **Trampa de Data Leakage en `id`:** La columna `id` separa por bloques los registros normales de los ataques. Debe eliminarse obligatoriamente antes de entrenar.
2. **Doble columna objetivo (`label` y `attack_cat`):** Ninguna de las dos puede entrar en `X` (variables predictoras); `label` será el objetivo binario y `attack_cat` el objetivo multiclase.
3. **Comodín `'-'` en `service`:** Más de la mitad de los flujos tienen `service = '-'` (puertos dinámicos o sin inspección DPI). No es un error: debe tratarse como categoría válida `'unknown_service'`.
4. **Categorías raras en `proto` y `state`:** Existen más de 130 protocolos de red distintos (algunos aparecen en Train y no en Test o viceversa), por lo que en el Paso 3 debemos alinear las categorías de forma segura.
5. **Desbalanceo extremo en ataques sigilosos:** Familias como `Worms` y `Shellcode` representan una fracción mínima frente a `Generic` o `Exploits`. Evaluar solo con *Accuracy* ocultaría fallos en ataques críticos.
