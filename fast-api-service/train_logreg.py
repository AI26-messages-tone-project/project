from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline

from app.ml.preprocess import lemmatize_text

# 1. Загрузка и разбиение данных
data = pd.read_csv("dataset_updated.csv")
labels = ["insult", "threat", "obscenity"]
thresholds = np.array([0.35, 0.30, 0.25])
seed = 42

targets = data[labels].to_numpy()
groups = targets @ np.array([1, 2, 4])

train_idx, test_idx = train_test_split(
    np.arange(len(data)), test_size=0.2, stratify=groups, random_state=seed
)
X_train, X_test = data["text"].iloc[train_idx], data["text"].iloc[test_idx]
y_train, y_test = targets[train_idx], targets[test_idx]

# 2. Сборка Pipeline: слова (с лемматизацией) + символы (по исходному тексту)
features = FeatureUnion(
    transformer_list=[
        (
            "words",
            TfidfVectorizer(
                preprocessor=lemmatize_text,
                ngram_range=(1, 2),
                min_df=3,
                dtype=np.float32,
            ),
        ),
        (
            "chars",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 4),
                min_df=8,
                dtype=np.float32,
            ),
        ),
    ]
)

logreg_pipeline = Pipeline(
    steps=[
        ("features", features),
        (
            "clf",
            OneVsRestClassifier(
                LogisticRegression(C=10.0, max_iter=300, random_state=seed)
            ),
        ),
    ]
)

# 3. Обучение и проверка на тесте с порогами (insult: 0.35, threat: 0.30, obscenity: 0.25)
print("Обучение LogisticRegression (слова + символы, C=10)...")
logreg_pipeline.fit(X_train, y_train)

probs = logreg_pipeline.predict_proba(X_test)
preds = (probs >= thresholds).astype(int)

print(f"F1-macro на тесте: {f1_score(y_test, preds, average='macro'):.4f}")
print(classification_report(y_test, preds, target_names=labels, zero_division=0))

# 4. Сохранение модели вместе с порогами и именами меток
artifacts_dir = Path("artifacts")
artifacts_dir.mkdir(exist_ok=True)

artifact = {
    "model_name": "logreg",
    "pipeline": logreg_pipeline,
    "labels": labels,
    "thresholds": thresholds.tolist(),
    "metrics": {"f1_macro_test": round(float(f1_score(y_test, preds, average="macro")), 4)},
}

output_path = artifacts_dir / "logreg_toxicity.joblib"
joblib.dump(artifact, output_path)
print(f"Артефакт успешно сохранён: {output_path}")
