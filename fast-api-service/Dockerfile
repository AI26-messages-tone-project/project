FROM python:3.12-slim AS base

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY artifacts ./artifacts
COPY alembic.ini .
COPY migrations ./migrations

FROM base AS tests

COPY requirements-dev.txt .
RUN pip install --no-cache-dir -r requirements-dev.txt

COPY tests ./tests

CMD ["python", "-m", "pytest", "-q", "tests"]

# Application environment
FROM base AS api

EXPOSE 8000

# Создание непривилегированного пользователя и группы
RUN groupadd --gid 14888 appgroup \
    && useradd --uid 14888 \
               --gid appgroup \
               --create-home \
               --shell /usr/sbin/nologin \
               appuser

# Запуск приложения от непривилегированного пользователя
USER appuser:appgroup

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
