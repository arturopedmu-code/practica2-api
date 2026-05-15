"""
model_service.py
================
Logica de carga y orquestacion de los tres artefactos:

    df_raw --> preprocessor.transform --> filter.transform --> practica2_model

- preprocessor.pkl : objeto BasePreprocess de Practica 1 (ya fitteado).
- filter.pkl       : objeto BaseFiltering de Practica 1 (ya fitteado).
- practica2_model.pkl : objeto Practica2Model del Repo 1.

Mantiene el modelo activo en memoria y permite recargarlo en caliente
(endpoint /model/upload).
"""
from __future__ import annotations

import json
import datetime as dt
from pathlib import Path

import joblib
import pandas as pd

# Importes necesarios para que joblib pueda deserializar los pickles.
# No se usan directamente, pero registran las clases en el espacio de modulos.
from src.preprocessing.base_preprocessing import BasePreprocess  # noqa: F401
from src.filtering.base_filtering import BaseFiltering           # noqa: F401
from src.practica2_model import Practica2Model                   # noqa: F401

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"


class ModelService:
    """Encapsula los tres artefactos y la prediccion de extremo a extremo."""

    def __init__(self):
        self.preprocessor = None
        self.feature_filter = None
        self.model = None
        self.feature_schema = None
        self.model_version = None
        self.loaded_at = None
        self.decision_threshold = 0.2   # se sobreescribe con el del feature_schema

    # ------------------------------------------------------------------
    # Carga de artefactos
    # ------------------------------------------------------------------
    def load_all(self):
        """Carga los tres artefactos desde artifacts/. Se llama al arrancar la API."""
        self.preprocessor = joblib.load(ARTIFACTS_DIR / "preprocessor.pkl")
        self.feature_filter = joblib.load(ARTIFACTS_DIR / "filter.pkl")
        self._load_model(ARTIFACTS_DIR / "practica2_model.pkl")
        self._load_schema(ARTIFACTS_DIR / "feature_schema.json")

    def _load_schema(self, path: Path):
        if path.exists():
            with open(path) as f:
                self.feature_schema = json.load(f)
            self.decision_threshold = self.feature_schema.get("decision_threshold", 0.2)

    def _load_model(self, path: Path):
        """Carga practica2_model.pkl y valida que tiene los metodos esperados."""
        model = joblib.load(path)
        self._validate_model(model)
        self.model = model
        self.model_version = getattr(model, "version", None) or _timestamp_version()
        self.loaded_at = dt.datetime.now().isoformat(timespec="seconds")

    @staticmethod
    def _validate_model(model):
        """Comprueba que el objeto subido tiene la interfaz que la API necesita."""
        required = ["predict", "predict_proba", "predict_interval"]
        missing = [m for m in required if not hasattr(model, m) or not callable(getattr(model, m))]
        if missing:
            raise ValueError(
                f"El modelo subido no tiene los metodos requeridos: {missing}. "
                f"Se esperaba un objeto tipo Practica2Model."
            )

    def reload_model_from_bytes(self, raw_bytes: bytes) -> dict:
        """Recarga el modelo activo desde los bytes de un .pkl (endpoint /model/upload)."""
        tmp_path = ARTIFACTS_DIR / "_uploaded_model.pkl"
        tmp_path.write_bytes(raw_bytes)
        try:
            self._load_model(tmp_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        # Si la validacion paso, lo dejamos como modelo activo oficial
        tmp_path.replace(ARTIFACTS_DIR / "practica2_model.pkl")
        return {"version": self.model_version, "loaded_at": self.loaded_at}

    # ------------------------------------------------------------------
    # Prediccion
    # ------------------------------------------------------------------
    def is_ready(self) -> bool:
        return all(x is not None for x in (self.preprocessor, self.feature_filter, self.model))

    def predict_one(self, raw_features: dict) -> dict:
        """
        Pipeline completo para un cliente.

        raw_features: dict con las columnas CRUDAS (las mismas que el CSV original).
        Devuelve: dict con p_default, p_low, p_high, decision, reason.
        """
        # 1. dict -> DataFrame de una fila
        df_raw = pd.DataFrame([raw_features])

        # 2. preprocesado de Practica 1. transform() devuelve (X, y); y sera None
        #    porque el payload no trae la columna target.
        X_pre, _ = self.preprocessor.transform(df_raw)

        # 3. filtrado de features de Practica 1
        X_fil = self.feature_filter.transform(X_pre)

        # 4. modelo final: probabilidad puntual + intervalo
        p_default = float(self.model.predict_proba(X_fil)[0, 1])
        p_low_arr, p_high_arr = self.model.predict_interval(X_fil)
        p_low = float(p_low_arr[0])
        p_high = float(p_high_arr[0])

        # 5. politica de derivacion
        width = p_high - p_low
        if width > self.decision_threshold:
            decision = "agent"
            reason = f"p_high - p_low = {width:.3f} > {self.decision_threshold}"
        else:
            decision = "auto"
            reason = f"p_high - p_low = {width:.3f} <= {self.decision_threshold}"

        return {
            "p_default": round(p_default, 4),
            "p_low": round(p_low, 4),
            "p_high": round(p_high, 4),
            "decision": decision,
            "reason": reason,
        }


def _timestamp_version() -> str:
    return "model-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S")


# Instancia unica compartida por toda la API (patron singleton sencillo)
service = ModelService()
