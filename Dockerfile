# Dockerfile opcional para la API de Practica 2.
# Construir:  docker build -t practica2-api .
# Ejecutar:   docker run -p 8080:8080 practica2-api

FROM python:3.11-slim

# uv para gestionar dependencias (igual que en local)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

WORKDIR /app

# Instalar dependencias primero (mejor cache de capas)
COPY pyproject.toml ./
RUN uv sync --no-dev

# Copiar el codigo y los artefactos
COPY api/ ./api/
COPY src/ ./src/
COPY artifacts/ ./artifacts/

EXPOSE 8080

# --host 0.0.0.0 para que sea accesible desde fuera del contenedor
CMD ["uv", "run", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8080"]
