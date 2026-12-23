import os
import secrets
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="session")
def client():
    # Получаем настройки тестовой базы
    db_name = os.environ["POSTGRES_DB"]
    db_user = quote(os.environ["POSTGRES_USER"], safe="")
    db_password = quote(os.environ["POSTGRES_PASSWORD"], safe="")

    if db_name != "toxicity_test_db":
        raise RuntimeError("Запуск тестов на рабочей БД запрещён")

    database_url = (
        f"postgresql+asyncpg://{db_user}:{db_password}@db:5432/{db_name}"
    )

    with pytest.MonkeyPatch.context() as env:
        env.setenv("DATABASE_URL", database_url)
        env.setenv("JWT_SECRET_KEY", secrets.token_hex(32))
        env.setenv("ADMIN_PASSWORD", secrets.token_urlsafe(32))

        from app.config import settings

        if settings.DATABASE_URL != database_url:
            raise RuntimeError("Некорректное подключение к тестовой БД")

        from app.main import app

        # Создаём тестовый клиент
        with TestClient(app) as test_client:
            yield test_client