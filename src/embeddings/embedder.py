"""Embeddings léxicos locales (TF-IDF por hashing): sin red, deterministas y sin costo.

Para producción se puede sustituir por un modelo neuronal respetando ``encode``.
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize


class Embedder:
    def __init__(self, dim: int = 2**13) -> None:
        stop = ["de", "la", "el", "los", "las", "que", "en", "y", "a", "un", "una", "del", "se", "por", "con",
                "para", "es", "al", "lo", "su", "sus", "como", "mas", "qué", "cual", "entre"]
        self._words = HashingVectorizer(n_features=dim, strip_accents="unicode", ngram_range=(1, 2),
                                        stop_words=stop, norm=None, alternate_sign=False)
        self._chars = HashingVectorizer(n_features=dim, strip_accents="unicode", analyzer="char_wb",
                                        ngram_range=(4, 5), norm=None, alternate_sign=False)

    def encode(self, texts: list[str]) -> np.ndarray:
        words = normalize(np.log1p(self._words.transform(texts).toarray()))
        chars = normalize(np.log1p(self._chars.transform(texts).toarray()))
        return normalize(np.hstack([words, 0.6 * chars])).astype(np.float32)
