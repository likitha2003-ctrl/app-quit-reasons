"""Everything from download to charts: python -m app_quit_reasons.pipeline"""

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import charts
from .classify import TYPES, ComplaintClassifier, embed, read_labels
from .download import download
from .load import DB, load
from .metrics import precision_recall_f1
from .topics import find_topics

RESULTS = Path("results")


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a percentage. Behaves sensibly for rare types, unlike the simple formula."""
    p, d = hits / n, 1 + z**2 / n
    middle = (p + z**2 / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return 100 * (middle - half), 100 * (middle + half)


def run_sql() -> None:
    with duckdb.connect(str(DB), read_only=True) as con:
        for path in sorted(Path("sql").glob("*.sql")):
            con.execute(path.read_text("utf-8")).df().to_csv(
                RESULTS / f"sql_{path.stem}.csv", index=False
            )


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    checks = load(download())
    (RESULTS / "data_checks.json").write_text(json.dumps(checks, indent=2), "utf-8")
    run_sql()

    with duckdb.connect(str(DB), read_only=True) as con:
        reviews = con.execute("SELECT * FROM complaints ORDER BY uid").df()
    vectors = embed(reviews["text"].tolist(), Path("data/embeddings.npy"))
    row_of = {uid: i for i, uid in enumerate(reviews["uid"])}

    labels, names = read_labels(), list(TYPES)
    Y = np.array([[int(t in row["types"]) for t in names] for row in labels])
    X = vectors[[row_of[row["uid"]] for row in labels]]
    is_train = np.array([row["split"] == "train" for row in labels])

    # The labelled reviews are a random sample, so their shares are the main result.
    shares = []
    for name, column in zip(names, Y.T, strict=True):
        low, high = wilson(int(column.sum()), len(Y))
        shares.append(
            {"type": name, "count": int(column.sum()), "percent": 100 * column.mean(),
             "low": low, "high": high}
        )  # fmt: skip
    shares = pd.DataFrame(shares).sort_values("percent", ascending=False)
    shares.to_csv(RESULTS / "reasons_labelled.csv", index=False)

    classifier = ComplaintClassifier().fit(X[is_train], Y[is_train])
    guesses = classifier.predict(X[~is_train])
    scores = pd.DataFrame(
        [
            {"type": n, **precision_recall_f1(t, g)._asdict()}
            for n, t, g in zip(names, Y[~is_train].T, guesses.T, strict=True)
        ]
    ).sort_values("f1", ascending=False)
    scores.to_csv(RESULTS / "classifier_scores.csv", index=False)

    predicted = pd.DataFrame(classifier.predict(vectors), columns=names)
    year = pd.to_datetime(reviews["posted"]).dt.year
    yearly = 100 * predicted.groupby(year).mean()
    counts = year.value_counts().sort_index()
    yearly.assign(low_star_reviews=counts).to_csv(RESULTS / "types_by_year.csv", index_label="year")
    enough = counts.index[counts >= 300]
    top = reviews["app"].value_counts().head(15).index
    app = (100 * predicted.groupby(reviews["app"]).mean()).loc[top]
    app.to_csv(RESULTS / "types_by_app.csv")

    charts.reasons(shares, RESULTS / "reasons.png")
    weak = set(scores.loc[scores["f1"] < 0.6, "type"])
    charts.by_year(charts.mark_weak(yearly.loc[enough], weak), RESULTS / "by_year.png")
    charts.by_app(charts.mark_weak(app, weak), RESULTS / "by_app.png")
    find_topics(reviews["text"].tolist(), vectors, predicted, RESULTS / "topics.csv")
    print(
        shares.round(1).to_string(index=False), scores.round(2).to_string(index=False), sep="\n\n"
    )


if __name__ == "__main__":
    main()
