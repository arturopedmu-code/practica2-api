"""
main.py
=======
API REST (FastAPI) que sirve el modelo de deteccion de impago de la Practica 2.

Arranque local:
    uv run uvicorn api.main:app --reload --port 8080

Documentacion automatica (Swagger UI):
    http://localhost:8080/docs

Endpoints:
    GET  /health        -> estado del servicio
    POST /predict       -> probabilidad de impago + intervalo + decision
    POST /model/upload  -> sube y activa un nuevo practica2_model.pkl
"""
from __future__ import annotations

import logging

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse

from api.schemas import (
    PredictRequest, PredictResponse,
    UploadResponse, HealthResponse,
)
from api.model_service import service

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("practica2-api")

app = FastAPI(
    title="Practica 2 - API de deteccion de impago",
    description=(
        "Sirve el modelo del Repo 1. Encadena preprocessor -> filter -> modelo "
        "y aplica la politica de derivacion (intervalo ancho -> agente humano)."
    ),
    version="1.0.0",
)


# ----------------------------------------------------------------------
# Ciclo de vida: cargar artefactos al arrancar
# ----------------------------------------------------------------------
@app.on_event("startup")
def _startup():
    try:
        service.load_all()
        logger.info("Artefactos cargados. Modelo version=%s", service.model_version)
    except Exception as e:
        # No tumbamos la API: /health reportara que el modelo no esta listo,
        # y se puede subir uno con /model/upload.
        logger.error("No se pudieron cargar los artefactos al arrancar: %s", e)


# ----------------------------------------------------------------------
# GET /health
# ----------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["infra"])
def health():
    """Estado del servicio y del modelo activo."""
    return HealthResponse(
        status="ok",
        model_loaded=service.is_ready(),
        model_version=service.model_version,
        decision_threshold=service.decision_threshold,
    )


# ----------------------------------------------------------------------
# POST /predict
# ----------------------------------------------------------------------
@app.post("/predict", response_model=PredictResponse, tags=["prediccion"])
def predict(request: PredictRequest):
    """
    Devuelve la probabilidad de impago de un cliente, su intervalo de
    incertidumbre `[p_low, p_high]` y la decision (`auto` / `agent`).

    El cuerpo es un JSON con las features CRUDAS del cliente (las mismas
    columnas del CSV original, sin preprocesar). Internamente:
    `df_raw -> preprocessor.transform -> filter.transform -> model`.
    """
    if not service.is_ready():
        raise HTTPException(
            status_code=503,
            detail="El modelo no esta cargado. Sube uno con POST /model/upload.",
        )
    try:
        # En local logueamos solo las claves del payload, no los valores (datos sensibles).
        logger.info("Prediccion solicitada (%d features)", len(request.features))
        result = service.predict_one(request.features)
        return PredictResponse(**result)
    except KeyError as e:
        raise HTTPException(status_code=422, detail=f"Falta una columna requerida: {e}")
    except Exception as e:
        logger.exception("Error durante la prediccion")
        raise HTTPException(status_code=500, detail=f"Error procesando la prediccion: {e}")


# ----------------------------------------------------------------------
# POST /model/upload
# ----------------------------------------------------------------------
@app.post("/model/upload", response_model=UploadResponse, tags=["modelo"])
async def upload_model(file: UploadFile = File(..., description="Artefacto practica2_model.pkl")):
    """
    Sube un nuevo `practica2_model.pkl`, lo valida (debe tener `predict`,
    `predict_proba` y `predict_interval`) y lo deja activo en memoria.
    Devuelve la version y el timestamp de carga.
    """
    if not file.filename.endswith(".pkl"):
        raise HTTPException(status_code=400, detail="El fichero debe ser un .pkl")
    try:
        raw = await file.read()
        info = service.reload_model_from_bytes(raw)
        logger.info("Modelo recargado via upload. version=%s", info["version"])
        return UploadResponse(
            status="ok",
            version=info["version"],
            loaded_at=info["loaded_at"],
            message="Modelo cargado, validado y activo.",
        )
    except ValueError as e:
        # Falla la validacion de metodos
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.exception("Error subiendo el modelo")
        raise HTTPException(status_code=500, detail=f"No se pudo cargar el modelo: {e}")


# ----------------------------------------------------------------------
# Raiz
# ----------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def root():
    return JSONResponse({
        "service": "Practica 2 - API de deteccion de impago",
        "docs": "/docs",
        "endpoints": ["GET /health", "POST /predict", "POST /model/upload"],
    })
