import pytest


def test_info(client):
    """Пункт 1 тестов. GET /info возвращает описание сервиса."""
    response = client.get("/info")

    assert response.status_code == 200

    data = response.json()

    assert data["service_name"] == "Toxicity Classification API"
    assert data["description"].strip()
    assert "svm" in data["loaded_models"]
    assert "logreg" in data["loaded_models"]
    
@pytest.mark.parametrize("model_name", ["svm", "logreg"])
def test_predict(client, model_name):
    """Пункт 2 тестов. Основной запрос возвращает ожидаемые код ответа и содержимое."""
    text = "Ты мудак"

    response = client.post(
        "/predict",
        json={
            "text": text,
            "model_name": model_name
        }
    )

    assert response.status_code == 201

    data = response.json()

    assert data["text"] == text
    assert data["model_name"] == model_name
    assert data["labels"] == ["insult"]
    assert data["id"] > 0
    
@pytest.mark.parametrize(
    "payload",
    [
        {"model_name": "svm"},
        {"text": "", "model_name": "svm"},
        {"text": None, "model_name": "svm"},
        {"text": 12345, "model_name": "svm"},
        {"text": ["Привет"], "model_name": "svm"},
        {"text": "Привет", "model_name": "unknown"},
    ]
)
def test_invalid_input(client, payload):
    """Пункт 3 тестов. Неверные входные данные дают 422"""
    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert "detail" in response.json()
    
    
@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer invalid-token"},
    ]
)
def test_delete_without_valid_token(client, headers):
    """Пункт 4 тестов. Запрос к защищённому маршруту без действительного токена даёт 401."""
    response = client.delete(
        "/predictions/1",
        headers=headers
    )

    assert response.status_code == 401
    
@pytest.mark.parametrize(
    "field, value",
    [
        ("text", "   "),
        ("text", "\t\n"),
        ("unexpected_field", True),
    ],
)
def test_predict_strict_validation(client, field, value):
    """Доп пункт. Проверка пробельных строк и неизвестных полей."""

    payload = {
        "text": "Привет!",
        "model_name": "svm",
    }

    payload[field] = value

    response = client.post("/predict", json=payload)

    assert response.status_code == 422

    assert any(
        error["loc"] == ["body", field]
        for error in response.json()["detail"]
    )


@pytest.fixture(scope="session")
def auth_headers(client):
    """Получение JWT тестового администратора."""
    from app.config import settings

    response = client.post(
        "/auth/login",
        data={
            "username": settings.ADMIN_USERNAME,
            "password": settings.ADMIN_PASSWORD,
        },
    )

    assert response.status_code == 200

    token = response.json()["access_token"]

    return {"Authorization": f"Bearer {token}"}

@pytest.fixture
def experiment_payload():
    """Корректные тестовые данные эксперимента."""

    return {
        "model_name": "logreg",
        "features_desc": "TEST: TF-IDF",
        "hyperparams": "C=10",
        "f1_macro": 0.846,
    }
    
@pytest.mark.parametrize(
    "field, value",
    [
        ("features_desc", ""),
        ("features_desc", "   "),
        ("hyperparams", ""),
        ("hyperparams", "\t\n"),
        ("unexpected_field", True),
        ("created_by", "someone"),
        ("f1_macro", True),
        ("f1_macro", False),
        ("f1_macro", "0.87"),
        ("f1_macro", -0.01),
        ("f1_macro", 1.01),
    ],
)
def test_experiment_validation(
    client,
    auth_headers,
    experiment_payload,
    field,
    value,
):
    """Проверка некорректных данных эксперимента."""

    experiment_payload[field] = value

    response = client.post(
        "/experiments",
        json=experiment_payload,
        headers=auth_headers,
    )

    assert response.status_code == 422

    assert any(
        error["loc"] == ["body", field]
        for error in response.json()["detail"]
    )
 
 
@pytest.mark.parametrize("score", [0, 0.87, 1])
def test_experiment_valid_score(
    client,
    auth_headers,
    experiment_payload,
    score,
):
    """Проверка допустимых и граничных значений F1-score."""

    experiment_payload["f1_macro"] = score

    response = client.post(
        "/experiments",
        json=experiment_payload,
        headers=auth_headers,
    )

    assert response.status_code == 201

    data = response.json()

    assert data["id"] > 0
    assert data["f1_macro"] == pytest.approx(score)
    assert data["model_name"] == experiment_payload["model_name"]
