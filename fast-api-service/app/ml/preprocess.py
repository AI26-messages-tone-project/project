import re
import unicodedata
from functools import lru_cache
import pymorphy3

_morph = pymorphy3.MorphAnalyzer()
_token_re = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)
_russian_word_re = re.compile(r"\b[а-яё]+\b")


@lru_cache(maxsize=200_000)
def _lemmatize_word(word: str) -> str:
    return _morph.parse(word)[0].normal_form


def lemmatize_text(text: str) -> str:
    """Предобработка для LogReg: токенизация + лемматизация."""
    tokens = _token_re.findall(text.lower())
    return " ".join(_lemmatize_word(token) for token in tokens)


def preprocess_svm_text(text: str) -> str:
    """Предобработка для SVM (Вариант 3): удаление пунктуации + нижний регистр + лемматизация."""
    no_punct = "".join(
        " " if unicodedata.category(char).startswith("P") else char
        for char in text
    )
    cleaned = re.sub(r"\s+", " ", no_punct).strip().lower()
    return _russian_word_re.sub(
        lambda match: _lemmatize_word(match.group()),
        cleaned,
    )
