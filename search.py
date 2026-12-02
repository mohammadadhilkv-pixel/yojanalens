"""Retrieval engine for YojanaLens.

The primary path uses SentenceTransformers + FAISS. If that stack is not
available (or the model cannot be downloaded), the class falls back to TF-IDF
cosine similarity so the Streamlit app remains usable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

DATA_PATH = Path(__file__).resolve().parent / "data" / "schemes.json"

try:  # optional semantic stack
    import faiss
    from sentence_transformers import SentenceTransformer

    HAS_SEMANTIC_STACK = True
except Exception:  # pragma: no cover - depends on the local environment
    HAS_SEMANTIC_STACK = False


class SchemeSearch:
    def __init__(self, data_path: str | Path = DATA_PATH) -> None:
        self.data_path = Path(data_path)
        self.records: list[dict[str, Any]] = json.loads(
            self.data_path.read_text(encoding="utf-8")
        )
        self.documents = [self._document_text(record) for record in self.records]

        self.engine = "tfidf"
        self.model: Any = None
        self.index: Any = None
        self.vectorizer: Any = None
        self.matrix: Any = None
        self._build()

    @staticmethod
    def _document_text(record: dict[str, Any]) -> str:
        tags = record.get("tags", [])
        if isinstance(tags, list):
            tags = " ".join(str(tag) for tag in tags)
        return " ".join(
            [
                str(record.get("name", "")),
                str(record.get("category", "")),
                str(record.get("state", "")),
                str(record.get("description", "")),
                str(record.get("eligibility", "")),
                str(record.get("benefits", "")),
                str(record.get("documents", "")),
                str(record.get("apply", "")),
                str(tags),
            ]
        )

    def _build(self) -> None:
        if HAS_SEMANTIC_STACK:
            try:
                self.model = SentenceTransformer(
                    "sentence-transformers/all-MiniLM-L6-v2"
                )
                embeddings = self.model.encode(
                    self.documents,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                embeddings = np.asarray(embeddings, dtype="float32")
                self.index = faiss.IndexFlatIP(embeddings.shape[1])
                self.index.add(embeddings)
                self.engine = "semantic"
                return
            except Exception:
                self.model = None
                self.index = None

        self._build_tfidf()

    def _build_tfidf(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.matrix = self.vectorizer.fit_transform(self.documents)
        self.engine = "tfidf"

    def categories(self) -> list[str]:
        return sorted({str(record["category"]) for record in self.records})

    def states(self) -> list[str]:
        return sorted({str(record["state"]) for record in self.records})

    def search(
        self,
        query: str,
        k: int = 4,
        category: str | None = None,
        state: str | None = None,
    ) -> list[dict[str, Any]]:
        query = query.strip()
        if not query:
            return []

        allowed = [
            index
            for index, record in enumerate(self.records)
            if (not category or category == "All" or record["category"] == category)
            and (not state or state == "All" or record["state"] == state)
        ]
        if not allowed:
            return []

        if self.engine == "semantic" and self.model is not None and self.index is not None:
            query_vector = self.model.encode(
                [query],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            query_vector = np.asarray(query_vector, dtype="float32")
            scores, indices = self.index.search(query_vector, len(self.records))
            score_map = {
                int(index): float(score)
                for index, score in zip(indices[0], scores[0])
            }
            ranked = sorted(
                allowed,
                key=lambda index: score_map.get(index, 0.0),
                reverse=True,
            )[: max(1, k)]
            return [
                {**self.records[index], "score": round(score_map.get(index, 0.0), 4)}
                for index in ranked
            ]

        from sklearn.metrics.pairwise import cosine_similarity

        query_vector = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vector, self.matrix).ravel()
        ranked = sorted(allowed, key=lambda index: similarities[index], reverse=True)[
            : max(1, k)
        ]
        return [
            {**self.records[index], "score": round(float(similarities[index]), 4)}
            for index in ranked
        ]


if __name__ == "__main__":
    import sys

    user_query = " ".join(sys.argv[1:]) or "income support for a small farmer"
    search = SchemeSearch()
    print(f"Retrieval engine: {search.engine}")
    for match in search.search(user_query, k=4):
        print(f"{match['score']:.3f}  {match['name']}")
