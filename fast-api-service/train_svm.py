from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from app.ml.preprocess import preprocess_svm_text

# 1. Загрузка и стратифицированное разбиение
data = pd.read_csv("dataset_updated.csv")
labels = ["insult", "threat", "obscenity"]
seed = 42

# (стратификация шла по всем 4 колонкам (включая normal))
strat_cols = ["normal", "insult", "threat", "obscenity"]
label_groups = data[strat_cols].astype(str).agg("".join, axis=1)

X_train, X_test, y_train, y_test = train_test_split(
    data["text"].fillna(""),
    data[labels].to_numpy(),
    test_size=0.2,
    random_state=seed,
    stratify=label_groups,
)

# 2. Сборка лучшего Pipeline: стоп-слова + без пунктуации + лемматизация + word(1,2) + char(2,2) + LinearSVC(C=3.0)
svm_pipeline = Pipeline(
    steps=[
        (
            "features",
            FeatureUnion(
                transformer_list=[
                    (
                        "word",
                        TfidfVectorizer(
                            preprocessor=preprocess_svm_text,
                            token_pattern=r"[^\W_]+",
                            ngram_range=(1, 2),
                            min_df=1,
                            lowercase=False,
                        ),
                    ),
                    (
                        "char",
                        TfidfVectorizer(
                            preprocessor=preprocess_svm_text,
                            analyzer="char_wb",
                            ngram_range=(2, 2),
                            min_df=2,
                            lowercase=False,
                        ),
                    ),
                ]
            ),
        ),
        ("clf", OneVsRestClassifier(LinearSVC(C=3.0, random_state=seed))),
    ]
)

# 3. Обучение и проверка на тесте (порог decision_function > 0 эквивалентен sigmoid >= 0.5)
print("Обучение LinearSVC (Вариант 3, C=3.0)...")
svm_pipeline.fit(X_train, y_train)

scores = svm_pipeline.decision_function(X_test)
probs = 1.0 / (1.0 + np.exp(-scores))
thresholds = np.array([0.5, 0.5, 0.5])
preds = (probs >= thresholds).astype(int)

f1_toxic = f1_score(y_test, preds, average="macro")
print(f"F1-macro по токсичным меткам на тесте: {f1_toxic:.4f}")
print(classification_report(y_test, preds, target_names=labels, zero_division=0))

# 4. Сохранение артефакта
artifacts_dir = Path("artifacts")
artifacts_dir.mkdir(exist_ok=True)

artifact = {
    "model_name": "svm",
    "pipeline": svm_pipeline,
    "labels": labels,
    "thresholds": thresholds.tolist(),
    "metrics": {"f1_macro_toxic_test": round(float(f1_toxic), 4)},
}

output_path = artifacts_dir / "svm_toxicity.joblib"
joblib.dump(artifact, output_path)
print(f"Артефакт успешно сохранён: {output_path}")
