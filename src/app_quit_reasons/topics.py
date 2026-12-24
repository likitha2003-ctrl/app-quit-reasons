"""BERTopic: let the computer group reviews by itself, then compare with the labelled types.

Runs on a random sample so it fits in a laptop's memory.
"""

from pathlib import Path

import numpy as np
import pandas as pd

SAMPLE = 8000


def find_topics(texts: list[str], vectors: np.ndarray, predicted: pd.DataFrame, out: Path) -> None:
    from bertopic import BERTopic
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    pick = np.random.default_rng(0).choice(len(texts), min(SAMPLE, len(texts)), replace=False)
    model = BERTopic(
        umap_model=UMAP(n_neighbors=15, n_components=5, metric="cosine", random_state=0),
        vectorizer_model=CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=5),
        min_topic_size=60,
    )
    topics, _ = model.fit_transform([texts[i] for i in pick], vectors[pick])
    sample = predicted.iloc[pick].assign(topic=topics)
    rows = []
    for topic, group in sample.groupby("topic"):
        shares = group.drop(columns="topic").mean().sort_values(ascending=False)
        rows.append(
            {
                "topic": "none" if topic == -1 else topic,
                "reviews": len(group),
                "words": ", ".join(w for w, _ in model.get_topic(topic)[:6]),
                "closest_type": shares.index[0],
                "share_of_that_type": round(shares.iloc[0], 2),
            }
        )
    pd.DataFrame(rows).sort_values("reviews", ascending=False).to_csv(out, index=False)
