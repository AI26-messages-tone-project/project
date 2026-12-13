Toxicity Classification API

Сервис на базе **FastAPI** и **SQLAlchemy** для multi-label классификации токсичности русскоязычных сообщений (`insult`, `threat`, `obscenity` или `normal`) с поддержкой двух моделей: **Logistic Regression** и **LinearSVC (SVM)**.

1. Подготовка и запуск

2. Обучите модели и сохраните артефакты в папку `artifacts/` (`logreg_toxicity.joblib` и `svm_toxicity.joblib`):

    bash

    ```
    python train_logreg.py
    python train_svm.py
    ```

    Используйте код с осторожностью.

3. Создайте файл `.env` из шаблона:

    bash

    ```
    cp .env.example .env
    ```

    Используйте код с осторожностью.

4. Запустите сервис и базу данных PostgreSQL одной командой:

    bash

    ```
    docker compose up --build -d
    ```

    Используйте код с осторожностью.


5. Документация Swagger UI

После запуска интерактивная документация доступна по адресу:
`http://localhost:8000/docs`

Для вызова защищённых методов (`DELETE /predictions/{id}`, `POST /experiments`) нажмите кнопку **Authorize** в Swagger UI и введите логин/пароль из `.env` (по умолчанию `admin` / `admin123`).

3. Примеры запросов `curl`

**Проверка информации о сервисе и готовности:**

bash

```
curl -X GET http://localhost:8000/info
curl -X GET http://localhost:8000/health
```

Используйте код с осторожностью.

**Предсказание токсичности (Logistic Regression):**

bash

```
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Я тебя найду и убью, идиот!", "model_name": "logreg"}'
```

Используйте код с осторожностью.

**Предсказание токсичности (SVM):**

bash

```
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Спасибо за помощь, отличная работа!", "model_name": "svm"}'
```

Используйте код с осторожностью.

**Получение JWT-токена и сохранение метрик эксперимента:**

bash

```
TOKEN=$(curl -s -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "username=admin&password=admin123" | python3 -c "import sys, json; print(json.load(sys.stdin)['access_token'])")

curl -X POST http://localhost:8000/experiments \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model_name": "svm",
    "features_desc": "Variant 3 (no punct + lemma) + word(1,2) + char(2,2) TF-IDF",
    "hyperparams": "LinearSVC C=3.0, threshold=0.0",
    "f1_macro": 0.8714
  }'
```

Используйте код с осторожностью.
