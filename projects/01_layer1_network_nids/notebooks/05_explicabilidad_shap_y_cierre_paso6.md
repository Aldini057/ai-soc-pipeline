# Explicabilidad Exacta `TreeSHAP` y Cierre de Capa 1 (Paso 6)

## 1. Decisiones Clave de Ingeniería Productiva

- **Exactitud matemática verificada:** El motor C++ `TreeSHAP` integrado en `LightGBM` reconstruye la probabilidad de cada predicción con un error máximo de **`2.35e-14`** (cero paquetes JIT externos requeridos).
- **Optimización de latencia unitaria (`40.29 ms` → `21.30 ms`):** Al desactivar la sobrecarga multiproceso para llamadas individuales (`n_jobs = 1` cuando el lote `< 512`), un flujo benigno se descarta en **`21.30 ms`** y un ataque completo (3 modelos + TreeSHAP + contrato JSON Pydantic) se explica en **`50.69 ms`**.

## 2. Ejemplo Real de Alerta Emitida hacia Capa 2 y Capa 3

Archivo generado y listo para las siguientes fases: `data/processed/sample_alerts_for_layer2.json`.

```json
{
  "layer1": {
    "flow_id": "flw_test_00002",
    "timestamp": "2026-12-03T16:19:24.059831Z",
    "protocol": "sctp",
    "service": "unknown",
    "verdict": "CRITICAL",
    "predicted_attack": "Exploits",
    "attack_probability": 0.998,
    "anomaly_score": 0.3522,
    "top_indicators": [
      {
        "feature": "proto",
        "value": "sctp",
        "shap_impact": 2.5827,
        "description": "Protocolo de transporte o red utilizado"
      },
      {
        "feature": "sttl",
        "value": 254,
        "shap_impact": 2.3597,
        "description": "TTL de paquetes origen (valores altos como 254 suelen delatar herramientas de ataque/inyección)"
      },
      {
        "feature": "ct_state_ttl",
        "value": 2,
        "shap_impact": 0.8156,
        "description": "Combinación repetitiva de estado de conexión y rango de TTL en ventana reciente"
      },
      {
        "feature": "ct_srv_dst",
        "value": 1,
        "shap_impact": 0.5133,
        "description": "Conexiones recientes hacia el mismo servicio y destino (posible saturación focalizada)"
      }
    ],
    "escalate_to_layer2": true,
    "raw_payload_sample": "POST /cgi-bin/user.sh HTTP/1.1 | User-Agent: () { :;}; /bin/bash -c 'cat /etc/passwd'"
  },
  "layer2": null,
  "layer3": null
}
```

