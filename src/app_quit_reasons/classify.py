"""Turn reviews into numbers (embeddings) and learn the complaint types from labels."""

import csv
from pathlib import Path

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .metrics import precision_recall_f1

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TYPES: dict[str, str] = yaml.safe_load(Path("labels/types.yaml").read_text("utf-8"))


def embed(texts: list[str], cache: Path) -> np.ndarray:
    """One 384-number vector per review. Saved, because this is the slow step."""
    if cache.exists():
        saved = np.load(cache)
        if len(saved) == len(texts):
            return saved
    from sentence_transformers import SentenceTransformer

    vectors = SentenceTransformer(MODEL, device="cpu").encode(
        texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True
    )
    np.save(cache, vectors.astype("float32"))
    return vectors


def read_labels(path: Path = Path("labels/labels.csv")) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["uid"] = int(row["uid"])
        row["types"] = set(filter(None, row["types"].split("|")))
        if unknown := row["types"] - set(TYPES):
            raise ValueError(f"unknown complaint types {unknown} on review {row['uid']}")
    return rows


def best_threshold(truth: np.ndarray, chance: np.ndarray) -> float:
    """The cut-off with the best F1. Only ever called with training labels."""
    options = np.arange(0.2, 0.81, 0.05)
    return float(max(options, key=lambda t: precision_recall_f1(truth, chance >= t).f1))


class ComplaintClassifier:
    """One logistic regression per type, since a review can have several types."""

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "ComplaintClassifier":
        self.models, self.thresholds = [], []
        folds = StratifiedKFold(5, shuffle=True, random_state=0)
        for y in Y.T:
            model = LogisticRegression(alpha=1 / 3, class_weight="balanced", max_iter=1000)
            held_out = cross_val_predict(model, X, y, cv=folds, method="predict_proba")[:, 1]
            self.thresholds.append(best_threshold(y, held_out))
            self.models.append(model.fit(X, y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        columns = [
            m.predict_proba(X)[:, 1] >= t for m, t in zip(self.models, self.thresholds, strict=True)
        ]
        return np.column_stack(columns).astype(int)
