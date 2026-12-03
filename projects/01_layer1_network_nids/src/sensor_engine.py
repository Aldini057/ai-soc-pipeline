"""
Paso 6 — Motor Productivo del Sensor Dual de Red (Capa 1) con Explicabilidad TreeSHAP.

Características clave de ingeniería:
1. EXPLICABILIDAD EXACTA SIN DEPENDENCIAS FRÁGILES:
   - Utiliza el motor C++ nativo `pred_contrib=True` de LightGBM (algoritmo exacto TreeSHAP
     de Lundberg & Lee), evitando instalar `numba`/`llvmlite` (compiladores JIT frecuentemente
     bloqueados por Windows Smart App Control en equipos corporativos).
2. OPTIMIZACIÓN DE LATENCIA EN TIEMPO REAL:
   - Ajusta dinámicamente `n_jobs=1` en `IsolationForest` para eventos individuales o micro-lotes
     pequeños (< 512 filas), eliminando la sobrecarga de hilos y reduciendo la latencia unitaria
     de ~40 ms a pocos milisegundos.
3. CONTRATO ESTRICTO DE SALIDA (`shared.schemas.Layer1NetworkResult`):
   - Calcula explicaciones SHAP únicamente para conexiones no benignas (`SUSPICIOUS`, `ALERT`, `CRITICAL`),
     filtrando el tráfico sano a máxima velocidad y emitiendo objetos validados para Capa 2 y Capa 3.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from shared.schemas import (
    Layer1NetworkResult,
    PipelineIncidentEnvelope,
    ShapIndicator,
    VerdictLevel,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
MODELS_DIR = PROJECT_DIR / "models"

# Diccionario curado de contexto técnico SOC para traducir variables matemáticas a lenguaje operativo
FEATURE_SOC_HINTS: dict[str, str] = {
    "sttl": "TTL de paquetes origen (valores altos como 254 suelen delatar herramientas de ataque/inyección)",
    "dttl": "TTL de respuesta del servidor destino",
    "ttl_gap": "Brecha abrupta de TTL entre origen y destino (posible inyección o suplantación)",
    "ct_state_ttl": "Combinación repetitiva de estado de conexión y rango de TTL en ventana reciente",
    "bytes_asymmetry_ratio": "Desbalance subida/bajada de bytes (exfiltración, flood o payload unidireccional)",
    "pkts_asymmetry_ratio": "Desbalance de paquetes enviados vs. recibidos (típico en puertos filtrados o SYN scan)",
    "bytes_per_pkt_src": "Tamaño medio real por paquete origen (~44 B sugiere paquetes vacíos de reconocimiento)",
    "bytes_per_pkt_dst": "Tamaño medio real por paquete de respuesta del destino",
    "sbytes": "Volumen total de bytes enviados desde el origen",
    "dbytes": "Volumen total de bytes respondidos por el destino",
    "total_bytes_log": "Magnitud logarítmica del volumen total transferido en la sesión",
    "rate": "Velocidad de transmisión del flujo (paquetes/segundo)",
    "rate_log": "Intensidad logarítmica de velocidad de ráfaga",
    "sload": "Carga de ancho de banda generada por el origen (bits/s)",
    "dload": "Carga de ancho de banda generada por el destino (bits/s)",
    "smean": "Media de bytes por paquete reportada por el flujo de origen",
    "dmean": "Media de bytes por paquete reportada por el destino",
    "dur": "Duración total de la conexión en segundos",
    "proto": "Protocolo de transporte o red utilizado",
    "service": "Servicio de aplicación detectado en el puerto",
    "state": "Estado final de la máquina de estados del protocolo",
    "tcp_seq_state": "Integridad del handshake TCP (0=no TCP, 1=half-open unilateral, 2=bidireccional)",
    "tcprtt": "Tiempo de ida y vuelta (RTT) en el establecimiento TCP",
    "synack": "Tiempo de respuesta SYN -> SYN-ACK del servidor",
    "handshake_synack_ratio": "Fracción del handshake consumida por la respuesta SYN-ACK",
    "ct_srv_src": "Conexiones recientes del mismo origen al mismo servicio",
    "ct_srv_dst": "Conexiones recientes hacia el mismo servicio y destino (posible saturación focalizada)",
    "ct_dst_ltm": "Conexiones recientes dirigidas a la misma IP destino",
    "ct_src_ltm": "Conexiones recientes originadas desde la misma IP",
    "ct_src_dport_ltm": "Conexiones recientes del mismo origen al mismo puerto destino",
    "ct_dst_sport_ltm": "Ráfaga de conexiones concentradas por puerto origen/destino",
    "ct_dst_src_ltm": "Insistencia repetitiva entre el mismo par IP origen e IP destino",
    "port_sweep_intensity": "Índice de barrido rápido de puertos desde un mismo origen",
    "target_focus_ratio": "Nivel de fijación repetitiva sobre un único objetivo",
    "response_body_len": "Tamaño del cuerpo de respuesta HTTP devuelto por el servidor",
    "ct_flw_http_mthd": "Cantidad de métodos HTTP invocados en el flujo",
}

PAYLOAD_RELEVANT_ATTACKS = {
    "Fuzzers",
    "Exploits",
    "Analysis",
    "Backdoor",
    "Shellcode",
    "Worms",
}


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class NetworkSensorEngine:
    """
    Motor unificado de Capa 1 listo para producción o simulación en tiempo real.
    Combina:
      - LightGBM Binario (Guardián de probabilidad calibrada + TreeSHAP C++)
      - Isolation Forest (Detector geométrico Zero-Day para rescate de anomalías)
      - LightGBM Multiclase (Atribución de las 9 familias de ataque solo cuando hay alerta)
    """

    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
        processed_dir: Path = PROCESSED_DIR,
        top_k_shap: int = 4,
    ) -> None:
        self.meta = json.loads((processed_dir / "feature_metadata.json").read_text(encoding="utf-8"))
        self.op_cfg = json.loads(
            (models_dir / "soc_operating_thresholds.json").read_text(encoding="utf-8")
        )
        self.iforest_bundle = joblib.load(models_dir / "isolation_forest_bundle.joblib")
        self.lgbm_bin_bundle = joblib.load(models_dir / "lgbm_binary_bundle.joblib")
        self.lgbm_multi_bundle = joblib.load(models_dir / "lgbm_multiclass_bundle.joblib")

        self.lgbm_features: list[str] = self.meta["lgbm_features"]
        self.iforest_features: list[str] = self.meta["iforest_features"]
        self.cat_cols: list[str] = self.meta["categorical_columns"]
        self.attack_classes: list[str] = self.lgbm_multi_bundle["attack_classes"]
        self.top_k_shap = top_k_shap

        self.lgbm_bin = self.lgbm_bin_bundle["model"]
        self.lgbm_multi = self.lgbm_multi_bundle["model"]
        self.scaler = self.iforest_bundle["scaler"]
        self.iforest = self.iforest_bundle["model"]
        self.cal = self.iforest_bundle["calibration"]

        thr = self.op_cfg["thresholds"]
        self.thr_suspicious: float = thr["prob_suspicious"]
        self.thr_alert: float = thr["prob_alert"]
        self.thr_critical: float = thr["prob_critical"]
        self.thr_anom_rescue: float = thr["anomaly_rescue_threshold"]
        self.layer2_services = set(self.op_cfg["escalation_services_for_layer2"])

    def _align_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in self.cat_cols:
            vocab = self.meta["categorical_encoders"][col]["vocab"]
            if not isinstance(out[col].dtype, pd.CategoricalDtype):
                freq_set = set(self.meta["categorical_encoders"][col]["frequent_categories"])
                mapped = out[col].astype(str).str.strip().str.lower().replace({"-": "unknown"})
                mapped = mapped.where(mapped.isin(freq_set), other="other")
                out[col] = pd.Categorical(mapped, categories=vocab, ordered=False)
            else:
                out[col] = out[col].cat.set_categories(vocab)
        return out

    def compute_exact_treeshap(
        self, X_lgb: pd.DataFrame, num_threads: int = -1
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Calcula valores TreeSHAP exactos usando el motor C++ interno de LightGBM.
        Devuelve:
          - `shap_matrix` de forma (n_filas, n_features) en escala log-odds
          - `base_values` de forma (n_filas,) (valor esperado base del árbol)
        """
        contribs = self.lgbm_bin.booster_.predict(
            X_lgb,
            num_iteration=self.lgbm_bin.best_iteration_,
            pred_contrib=True,
            num_threads=num_threads,
        )
        shap_matrix = contribs[:, :-1]
        base_values = contribs[:, -1]
        return shap_matrix, base_values

    def _decide_verdict(self, prob: float, anom_score: float) -> VerdictLevel:
        if prob >= self.thr_critical or (prob >= self.thr_alert and anom_score >= self.thr_anom_rescue):
            return VerdictLevel.CRITICAL
        if prob >= self.thr_alert:
            return VerdictLevel.ALERT
        if prob >= self.thr_suspicious or anom_score >= self.thr_anom_rescue:
            return VerdictLevel.SUSPICIOUS
        return VerdictLevel.BENIGN

    def inspect_processed_dataframe(
        self,
        df: pd.DataFrame,
        flow_id_prefix: str = "flw",
        payload_samples: Optional[dict[int, str]] = None,
    ) -> list[PipelineIncidentEnvelope]:
        """
        Evalúa un DataFrame ya preprocesado (1 o N flujos) y devuelve sobres validados
        `PipelineIncidentEnvelope` listos para viajar a la Capa 2 y Capa 3.
        """
        aligned = self._align_categoricals(df.reset_index(drop=True))
        X_lgb = aligned[self.lgbm_features]
        X_if = aligned[self.iforest_features].to_numpy(dtype="float32")

        # Optimización clave de tiempo real: evita barreras OpenMP/multiproceso en lotes chicos (< 256 filas)
        is_small_batch = len(aligned) < 256
        n_threads_lgb = 1 if is_small_batch else -1
        self.iforest.n_jobs = 1 if len(aligned) < 512 else -1

        probs = np.asarray(
            self.lgbm_bin.booster_.predict(
                X_lgb,
                num_iteration=self.lgbm_bin.best_iteration_,
                num_threads=n_threads_lgb,
            ),
            dtype="float64",
        )
        raw_if = -self.iforest.score_samples(self.scaler.transform(X_if))
        z = (raw_if - self.cal["offset"]) / max(self.cal["scale"], 1e-6)
        anom_scores = np.asarray(_sigmoid(z), dtype="float64")

        verdicts = [self._decide_verdict(float(probs[i]), float(anom_scores[i])) for i in range(len(aligned))]
        flagged_idx = [i for i, v in enumerate(verdicts) if v != VerdictLevel.BENIGN]

        # Cascada: solo ejecutamos el clasificador de 10 familias y TreeSHAP en eventos NO benignos
        multi_preds: dict[int, str] = {}
        shap_by_row: dict[int, np.ndarray] = {}

        if flagged_idx:
            X_flagged = X_lgb.iloc[flagged_idx]
            multi_probs = np.asarray(
                self.lgbm_multi.booster_.predict(
                    X_flagged,
                    num_iteration=self.lgbm_multi.best_iteration_,
                    num_threads=n_threads_lgb,
                )
            )
            if multi_probs.ndim == 1:
                multi_probs = multi_probs.reshape(1, -1)
            pred_cls_indices = np.argmax(multi_probs, axis=1)
            shap_mat, _ = self.compute_exact_treeshap(X_flagged, num_threads=n_threads_lgb)

            for pos, row_idx in enumerate(flagged_idx):
                cls_name = self.attack_classes[int(pred_cls_indices[pos])]
                # Si fue rescatado por anomalía pura y el multiclase dijo Normal, marcamos Anomalous_ZeroDay
                if cls_name == "Normal" and verdicts[row_idx] != VerdictLevel.BENIGN:
                    cls_name = "Anomalous_ZeroDay_Candidate"
                multi_preds[row_idx] = cls_name
                shap_by_row[row_idx] = shap_mat[pos]

        envelopes: list[PipelineIncidentEnvelope] = []
        for i in range(len(aligned)):
            verdict = verdicts[i]
            proto_val = str(aligned.at[i, "proto"])
            service_val = str(aligned.at[i, "service"])
            payload_str = payload_samples.get(i) if payload_samples else None

            if verdict == VerdictLevel.BENIGN:
                predicted_attack = "Normal"
                indicators: list[ShapIndicator] = []
                escalate_l2 = False
            else:
                predicted_attack = multi_preds[i]
                row_shap = shap_by_row[i]
                # Priorizamos las variables que más empujaron positivamente hacia el ataque
                pos_order = np.argsort(-row_shap)[: self.top_k_shap]
                indicators = []
                for feat_idx in pos_order:
                    impact = float(row_shap[feat_idx])
                    if impact <= 0.0:
                        continue
                    fname = self.lgbm_features[int(feat_idx)]
                    raw_val = aligned.at[i, fname]
                    if isinstance(raw_val, (np.floating, float)):
                        clean_val: float | int | str = round(float(raw_val), 4)
                    elif isinstance(raw_val, (np.integer, int)):
                        clean_val = int(raw_val)
                    else:
                        clean_val = str(raw_val)

                    indicators.append(
                        ShapIndicator(
                            feature=fname,
                            value=clean_val,
                            shap_impact=round(impact, 4),
                            description=FEATURE_SOC_HINTS.get(fname, "Variable estadística del flujo de red"),
                        )
                    )

                escalate_l2 = bool(
                    payload_str is not None
                    or service_val in self.layer2_services
                    or predicted_attack in PAYLOAD_RELEVANT_ATTACKS
                )

            l1_result = Layer1NetworkResult(
                flow_id=f"{flow_id_prefix}_{i:05d}",
                protocol=proto_val,
                service=service_val,
                verdict=verdict,
                predicted_attack=predicted_attack,
                attack_probability=round(float(probs[i]), 4),
                anomaly_score=round(float(anom_scores[i]), 4),
                top_indicators=indicators,
                escalate_to_layer2=escalate_l2,
                raw_payload_sample=payload_str,
            )
            envelopes.append(PipelineIncidentEnvelope(layer1=l1_result))

        return envelopes
