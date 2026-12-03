"""
Contratos de datos estándar (Schemas) para el sistema AI-SOC en cascada.

Este archivo es el "pegamento" arquitectónico entre los 3 subproyectos:
  1. Proyecto 1 (Capa 1 - Red): Produce `Layer1NetworkResult`
  2. Proyecto 2 (Capa 2 - Payloads): Consume alertas con payload y produce `Layer2PayloadResult`
  3. Proyecto 3 (Capa 3 - SOC LLM): Consume la evidencia previa y produce `Layer3SocReport`
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class VerdictLevel(str, Enum):
    """Nivel de veredicto estandarizado en todo el pipeline."""

    BENIGN = "BENIGN"          # Tráfico normal descartado en < 1 ms
    SUSPICIOUS = "SUSPICIOUS"  # Anomalía o probabilidad moderada: requiere revisión/escalado
    ALERT = "ALERT"            # Ataque detectado con alta confianza
    CRITICAL = "CRITICAL"      # Ataque confirmado en múltiples capas


class ShapIndicator(BaseModel):
    """Explicación individual de una variable de red calculada con SHAP."""

    feature: str = Field(..., description="Nombre de la variable de red (ej. ct_dst_sport_ltm)")
    value: float | int | str = Field(..., description="Valor observado en la conexión")
    shap_impact: float = Field(
        ...,
        description="Contribución matemática al riesgo (+ empuja hacia ataque, - hacia normal)",
    )
    description: Optional[str] = Field(
        default=None,
        description="Contexto técnico breve para el analista o el LLM",
    )


class Layer1NetworkResult(BaseModel):
    """Contrato de salida del Proyecto 1: Sensor Dual de Red (LightGBM + Isolation Forest)."""

    flow_id: str = Field(..., description="Identificador único del flujo analizado")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Fecha y hora UTC de evaluación",
    )
    protocol: str = Field(..., description="Protocolo de transporte/red (tcp, udp, arp, etc.)")
    service: str = Field(default="-", description="Servicio detectado (http, dns, ssh, ftp, -)")
    verdict: VerdictLevel = Field(..., description="Veredicto del filtro rápido de red")
    predicted_attack: str = Field(
        ...,
        description="Categoría predicha por LightGBM ('Normal' o una de las 9 familias de ataque)",
    )
    attack_probability: float = Field(
        ..., ge=0.0, le=1.0, description="Probabilidad supervisada de que sea un ataque [0.0 - 1.0]"
    )
    anomaly_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Puntaje normalizado de rareza según Isolation Forest (detección Zero-Day)",
    )
    top_indicators: list[ShapIndicator] = Field(
        default_factory=list,
        description="Variables principales que justifican la decisión del modelo",
    )
    escalate_to_layer2: bool = Field(
        default=False,
        description="True si el evento es sospechoso y contiene URL/query/comando por inspeccionar",
    )
    raw_payload_sample: Optional[str] = Field(
        default=None,
        description="Muestra opcional de URL, petición HTTP o comando para la Capa 2",
    )


class Layer2PayloadResult(BaseModel):
    """Contrato de salida del Proyecto 2: Inspector Profundo de Payloads/URLs (Transformer)."""

    flow_id: str = Field(..., description="ID del flujo original evaluado en Capa 1")
    inspected_type: Literal["url", "http_query", "command", "none"] = Field(
        ..., description="Tipo de artefacto de texto inspeccionado"
    )
    is_malicious_payload: bool = Field(..., description="True si se detecta código o URL maliciosa")
    threat_category: str = Field(
        ...,
        description="Clasificación del payload (Benign, Phishing, SQLi, XSS, Obfuscated_Command)",
    )
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confianza del modelo NLP")
    escalate_to_layer3: bool = Field(
        default=False,
        description="True si el incidente requiere análisis contextual y reporte para el SOC",
    )


class Layer3SocReport(BaseModel):
    """Contrato de salida del Proyecto 3: Analista IA del SOC (LLM Local + MITRE ATT&CK)."""

    flow_id: str = Field(..., description="ID del flujo/incidente")
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    summary_es: str = Field(..., description="Diagnóstico ejecutivo claro en español")
    mitre_tactic: str = Field(..., description="Táctica MITRE ATT&CK (ej. TA0043 - Reconnaissance)")
    mitre_technique: str = Field(
        ..., description="Técnica MITRE ATT&CK (ej. T1046 - Network Service Discovery)"
    )
    recommended_actions: list[str] = Field(
        default_factory=list,
        description="Acciones concretas sugeridas para contención o ajuste de firewall",
    )
    sigma_rule_draft: Optional[str] = Field(
        default=None, description="Borrador opcional de regla Sigma para detección futura"
    )


class PipelineIncidentEnvelope(BaseModel):
    """Sobre completo que viaja de principio a fin por las 3 capas del sistema."""

    layer1: Layer1NetworkResult
    layer2: Optional[Layer2PayloadResult] = None
    layer3: Optional[Layer3SocReport] = None


if __name__ == "__main__":
    # Prueba rápida de validación del contrato arquitectónico (Smoke Test)
    demo_alert = PipelineIncidentEnvelope(
        layer1=Layer1NetworkResult(
            flow_id="flw_demo_0001",
            protocol="tcp",
            service="http",
            verdict=VerdictLevel.ALERT,
            predicted_attack="Reconnaissance",
            attack_probability=0.96,
            anomaly_score=0.84,
            top_indicators=[
                ShapIndicator(
                    feature="ct_dst_sport_ltm",
                    value=38,
                    shap_impact=0.44,
                    description="Alta repetición de conexiones hacia puertos destino en ventana corta",
                ),
                ShapIndicator(
                    feature="bytes_per_pkt_src",
                    value=44.0,
                    shap_impact=0.29,
                    description="Paquetes pequeños característicos de sondeo SYN",
                ),
            ],
            escalate_to_layer2=True,
            raw_payload_sample="GET /admin/config.php?id=1' OR '1'='1 HTTP/1.1",
        )
    )
    print("Contrato validado correctamente. Ejemplo de salida JSON estándar:")
    print(demo_alert.model_dump_json(indent=2))
