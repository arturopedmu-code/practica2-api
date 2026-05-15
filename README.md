# Practica 2 - Repo 2: API REST con FastAPI

API local que sirve el modelo de **deteccion de impago** generado en el Repo 1.
Carga tres artefactos y los encadena en cada prediccion:

```
df_raw  -->  preprocessor.transform  -->  filter.transform  -->  practica2_model
```

## Estructura del repo

```
practica2-api/
├── api/
│   ├── main.py            # FastAPI: endpoints /health, /predict, /model/upload
│   ├── schemas.py         # modelos Pydantic (request/response)
│   └── model_service.py   # carga y orquestacion de los 3 artefactos
├── src/
│   ├── preprocessing/base_preprocessing.py   # clase BasePreprocess (Practica 1)
│   ├── filtering/base_filtering.py           # clase BaseFiltering (Practica 1)
│   └── practica2_model.py                    # clase Practica2Model (Repo 1)
├── artifacts/             # <-- colocar aqui los .pkl y el .json (ver abajo)
├── pyproject.toml
├── Dockerfile             # opcional
└── README.md
```

## Artefactos necesarios (no incluidos en el repo)

Coloca en `artifacts/`:

| Fichero | Origen |
|---|---|
| `preprocessor.pkl` | Practica 1 (objeto `BasePreprocess` fitteado) |
| `filter.pkl` | Practica 1 (objeto `BaseFiltering` fitteado) |
| `practica2_model.pkl` | Repo 1 (lo genera `practica2_notebook.ipynb`) |
| `feature_schema.json` | Repo 1 (idem) |

## Instalacion y ejecucion (local, con uv)

```bash
# 1. Instalar uv: https://docs.astral.sh/uv/
# 2. Instalar dependencias
uv sync

# 3. Arrancar la API
uv run uvicorn api.main:app --reload --port 8080
```

La API queda en `http://localhost:8080`. Documentacion interactiva (Swagger UI) en
**http://localhost:8080/docs** — desde ahi se pueden probar los dos endpoints sin escribir
codigo.

## Endpoints

### `GET /health`
Estado del servicio y del modelo activo.

```bash
curl http://localhost:8080/health
```
```json
{"status":"ok","model_loaded":true,"model_version":"model-20250514-1812","decision_threshold":0.2}
```

### `POST /predict`
Recibe las features **crudas** de un cliente y devuelve la probabilidad de impago, el
intervalo de incertidumbre y la decision.

```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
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
  }'
```
```json
{
  "p_default": 0.31,
  "p_low": 0.22,
  "p_high": 0.41,
  "decision": "agent",
  "reason": "p_high - p_low = 0.190 > 0.2"
}
```

> **Nota.** El payload de ejemplo lleva solo algunas columnas por brevedad. El
> `preprocessor` de Practica 1 selecciona internamente las columnas que necesita
> (`raw_predictors_vars`); las que falten se imputan. Para resultados fiables,
> envia todas las columnas del CSV original.

### `POST /model/upload`
Sube un nuevo `practica2_model.pkl`, lo valida (debe tener `predict`, `predict_proba`
y `predict_interval`) y lo deja activo en memoria sin reiniciar la API.

```bash
curl -X POST http://localhost:8080/model/upload \
  -F "file=@artifacts/practica2_model.pkl"
```
```json
{
  "status": "ok",
  "version": "model-20250514-1815",
  "loaded_at": "2025-05-14T18:15:03",
  "message": "Modelo cargado, validado y activo."
}
```

## Regla de decision

`decision = "agent"` si `p_high - p_low > 0.2`; en caso contrario `"auto"`.
El umbral se lee de `feature_schema.json` (clave `decision_threshold`).

## Docker (opcional)

```bash
docker build -t practica2-api .
docker run -p 8080:8080 practica2-api
```

## Notas

- **Primera ejecucion con internet.** El `TextEncoder` de `skrub` (dentro de
  `preprocessor.pkl`) descarga el modelo `intfloat/e5-small-v2` de HuggingFace la
  primera vez.
- **No se loguea el payload completo** (datos sensibles): solo el numero de features.
- **Si `/health` devuelve `model_loaded: false`**, falta algun artefacto en `artifacts/`
  o hay un desajuste de versiones de librerias al deserializar. Revisa los logs de arranque.
