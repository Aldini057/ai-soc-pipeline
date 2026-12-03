# Ingeniería de Variables y Limpieza Anti-Leakage (Paso 3)

## 1. Resumen de Particiones Generadas (`data/processed/`)

- **`train.parquet`:** `149,038` flujos (`47,600` flujos 100% Normales reservados para entrenar `Isolation Forest` + el total para `LightGBM`).
- **`val.parquet`:** `26,303` flujos estratificados por familia de ataque (para calibrar *early stopping* y umbral de Falsos Positivos sin tocar `Test`).
- **`test.parquet`:** `82,332` flujos (partición oficial intacta para evaluación final).
- **Compresión y velocidad:** De `45.47 MB` en CSV (`~1,365 ms` de lectura) bajó a **`17.56 MB`** en Parquet (`~97.6 ms` de lectura en caliente, **14x más rápido**).

## 2. Saneamiento y Prevención de Data Leakage

| Columna / Caso | Acción Aplicada | Razón de Ciberseguridad / ML |
| :--- | :--- | :--- |
| `id` | **Eliminada** | Ordenada por bloques de captura; causaba fuga directa de la etiqueta. |
| `stcpb`, `dtcpb` | **Reemplazadas por `tcp_seq_state`** | Los números de secuencia TCP iniciales de 32 bits son pseudoaleatorios por RFC; conservar su estado (`0`=no TCP, `1`=half-open, `2`=bidireccional) retiene toda la señal de seguridad sin memorizar ruido. |
| `is_ftp_login` | **Normalizada a `{0, 1}`** | Corrección de valores espurios (`2` y `4`) presentes en los CSV originales. |
| `service = '-'` | **Renombrada a `'unknown'`** | Representa puertos dinámicos o tráfico sin inspección DPI (53.7% de los flujos). |
| `proto`, `service`, `state` | **Vocabulario ajustado solo en `Train` (`>= 25` casos -> `'other'`)** | Evita fallos cuando llegan estados o protocolos nuevos en `Test` (`ACC`, `CLO`) o en producción real. |

## 3. Nuevas Variables de Dominio de Red (11 variables)

| Variable | Fórmula / Lógica | Qué detecta en un SOC |
| :--- | :--- | :--- |
| `tcp_seq_state` | `(stcpb > 0) + (dtcpb > 0)` | Conexiones TCP a medio abrir (*SYN Scan* / *SYN Flood*) vs. sesiones completas. |
| `bytes_asymmetry_ratio` | `sbytes / (dbytes + 1)` | Exfiltración de datos, *Exploits* o *Floods* con desbalance extremo de subida. |
| `pkts_asymmetry_ratio` | `spkts / (dpkts + 1)` | Sondeos de puertos filtrados donde el origen envía paquetes sin recibir respuesta. |
| `bytes_per_pkt_src` | `sbytes / max(spkts, 1)` | Paquetes mínimos vacíos (~44 B de reconocimiento) vs. carga pesada. |
| `bytes_per_pkt_dst` | `dbytes / max(dpkts, 1)` | Tamaño medio real de respuesta del servidor. |
| `total_bytes_log` | `log1p(sbytes + dbytes)` | Estabiliza colas pesadas de red para detección geométrica en `Isolation Forest`. |
| `rate_log` | `log1p(max(rate, 0))` | Escala logarítmica de bits/segundo para distinguir ráfagas de alta velocidad. |
| `handshake_synack_ratio` | `synack / (tcprtt + 1e-6)` | Anomalías de tiempos de respuesta en el *3-Way Handshake* TCP. |
| `port_sweep_intensity` | `ct_dst_sport_ltm / max(ct_src_ltm, 1)` | Barridos rápidos de puertos por una misma IP origen (*Reconnaissance*). |
| `target_focus_ratio` | `ct_dst_src_ltm / max(ct_src_ltm, 1)` | Martilleo repetitivo hacia un único destino (*DoS* / Fuerza Bruta / *Fuzzers*). |
| `ttl_gap` | `abs(sttl - dttl)` | Discrepancias fuertes de *Time-To-Live* típicas de herramientas de inyección de paquetes. |
