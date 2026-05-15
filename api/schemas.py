"""
schemas.py
==========
Modelos Pydantic para validar requests y responses de la API.
"""
from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


# ----------------------------------------------------------------------
# /predict
# ----------------------------------------------------------------------
class PredictRequest(BaseModel):
    """
    Payload de /predict: las features CRUDAS de un cliente, tal cual salen del
    CSV original (sin preprocesar). Se aceptan como un diccionario abierto
    porque son ~100 columnas; el preprocessor de Practica 1 ya sabe cuales
    necesita y las selecciona internamente.

    Las columnas que falten o sobren las gestiona el preprocessor (imputacion,
    seleccion de raw_predictors_vars). Aun asi se recomienda enviar todas.
    """
    features: dict[str, Any] = Field(
        ...,
        description="Diccionario columna -> valor con las features crudas del cliente.",
        json_schema_extra={
            "example": {
                "loan_amnt": 10000, "term": " 36 months", "int_rate": 11.44,
                "installment": 329.48, "grade": "B", "sub_grade": "B4",
                "emp_title": "teacher", "emp_length": "10+ years",
                "home_ownership": "RENT", "annual_inc": 55000.0,
                "verification_status": "Not Verified", "purpose": "credit_card",
                "dti": 18.24, "earliest_cr_line": "Aug-2003",
                "fico_range_low": 675, "fico_range_high": 679,
                "open_acc": 9, "revol_bal": 12345, "revol_util": 45.6,
                "total_acc": 22, "desc": "DESCONOCIDO"
            }
        },
    )


class PredictResponse(BaseModel):
    """Respuesta de /predict, exactamente con el formato que pide el enunciado."""
    p_default: float = Field(..., description="Probabilidad puntual de impago.")
    p_low: float = Field(..., description="Limite inferior del intervalo de probabilidad.")
    p_high: float = Field(..., description="Limite superior del intervalo de probabilidad.")
    decision: Literal["auto", "agent"] = Field(
        ..., description="'agent' si el intervalo es ancho (incierto), 'auto' si es estrecho."
    )
    reason: str = Field(..., description="Justificacion legible de la decision.")

    model_config = {
        "json_schema_extra": {
            "example": {
                "p_default": 0.31, "p_low": 0.22, "p_high": 0.41,
                "decision": "agent", "reason": "p_high - p_low = 0.190 > 0.2",
            }
        }
    }


# ----------------------------------------------------------------------
# /model/upload
# ----------------------------------------------------------------------
class UploadResponse(BaseModel):
    """Respuesta de /model/upload."""
    status: str = Field(..., description="'ok' si el modelo se cargo y valido correctamente.")
    version: str = Field(..., description="Identificador de version del modelo activo.")
    loaded_at: str = Field(..., description="Timestamp ISO de la carga.")
    message: str = Field(..., description="Mensaje informativo.")


# ----------------------------------------------------------------------
# /health
# ----------------------------------------------------------------------
class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None = None
    decision_threshold: float | None = None
