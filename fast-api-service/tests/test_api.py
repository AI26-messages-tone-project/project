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