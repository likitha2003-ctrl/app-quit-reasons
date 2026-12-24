import csv
from pathlib import Path

import duckdb
import numpy as np
import pytest

from app_quit_reasons.classify import TYPES, ComplaintClassifier, read_labels
from app_quit_reasons.load import load
from app_quit_reasons.pipeline import wilson

HEADER = ["UID", "app_name", "rating", "date", "review", "likes", "response", "pred_gpt4"]
ROWS = [
    [1, "a", 1, "March 29, 2011", "It crashes every single time I open it", 3, "Sorry!", 5],
    [2, "a", 1, "March 29, 2011", "It crashes every single time I open it", 0, "", 5],
    [3, "a", 5, "May 01, 2012", "Lovely app, thank you so much for it", 1, "", 1],
    [4, "b", 2, "May 02, 2012", "meh", 0, "", 1],
    [5, "b", 1, "May 03, 2012", "", 0, "", 1],
]


@pytest.fixture
def db(tmp_path):
    with (tmp_path / "x.csv").open("w", newline="") as f:
        csv.writer(f).writerows([HEADER, *ROWS])
    path = tmp_path / "x.duckdb"
    return path, load(tmp_path / "x.csv", path)


def test_checks_and_duplicate_removal(db):
    _, checks = db
    assert (checks["rows"], checks["empty_reviews"], checks["exact_duplicates"]) == (5, 1, 1)
    assert checks["complaints_kept"] == 1  # one duplicate, one too short, one empty, one happy


def test_predictions_of_other_models_are_never_loaded(db):
    with duckdb.connect(str(db[0])) as con:
        columns = [r[0] for r in con.execute("DESCRIBE reviews").fetchall()]
    assert not [c for c in columns if c.startswith("pred")]


def test_sql_answers(db):
    with duckdb.connect(str(db[0])) as con:
        run = lambda n: con.execute(next(Path("sql").glob(f"{n}_*")).read_text()).fetchall()  # noqa: E731
        assert run(1) == [("a", 3, 60.0), ("b", 2, 40.0)]
        assert run(2) == [(2011, 2, 1.0), (2012, 3, 2.67)]
        assert run(3) == [(2011, 2, 100.0), (2012, 2, 66.7)]
        assert run(4) == [(1, 3, 33.3), (2, 1, 0.0), (5, 1, 0.0)]
        assert run(5)[0][0] == 1


def test_labels_are_complete_and_split_in_half():
    rows = read_labels()
    assert len({r["uid"] for r in rows}) == 400
    assert sum(r["split"] == "train" for r in rows) == 200


def test_classifier_learns_something_obvious():
    rng = np.random.default_rng(0)
    Y = rng.integers(0, 2, (100, len(TYPES)))
    X = Y + rng.normal(0, 0.1, Y.shape)
    model = ComplaintClassifier().fit(X, Y)
    assert (model.predict(X) == Y).mean() > 0.98


def test_wilson_interval():
    low, high = wilson(10, 100)
    assert low == pytest.approx(5.52, abs=0.01) and high == pytest.approx(17.44, abs=0.01)
