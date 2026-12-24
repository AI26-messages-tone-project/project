from pathlib import Path

import joblib
import numpy as np


def load_artifacts(directory: str) -> dict[str, dict]:
    """Загрузка обученных моделей из директории artifacts."""

    artifacts = {}

    for name in ("logreg", "svm"):
        path = Path(directory) / f"{name}_toxicity.joblib"

        if path.exists():
            artifacts[name] = joblib.load(path)

    return artifacts


def classify_text(
    text: str,
    artifact: dict,
) -> tuple[list[str], dict[str, float]]:
    """Определение категорий токсичности сообщения."""

    pipeline = artifact["pipeline"]
    labels_order = artifact["labels"]
    thresholds = np.array(artifact["thresholds"])

    # Получение оценок модели
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba([text])[0]
    else:
        scores = pipeline.decision_function([text])[0]
        probs = 1.0 / (1.0 + np.exp(-scores))

    # Определение категорий с учётом порогов
    labels = [
        label
        for label, flag in zip(labels_order, probs >= thresholds)
        if flag
    ]

    # Формирование словаря оценок
    probabilities = {
        label: round(float(prob), 4)
        for label, prob in zip(labels_order, probs)
    }

    return labels or ["normal"], probabilities