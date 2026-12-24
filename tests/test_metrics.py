import numpy as np
import pytest
from sklearn.metrics import precision_recall_fscore_support

from app_quit_reasons.metrics import precision_recall_f1


@pytest.mark.parametrize("seed", range(20))
def test_matches_scikit_learn(seed):
    rng = np.random.default_rng(seed)
    truth, guess = rng.integers(0, 2, 60), rng.integers(0, 2, 60)
    p, r, f, _ = precision_recall_fscore_support(truth, guess, average="binary")
    assert precision_recall_f1(truth, guess)[:3] == pytest.approx((p, r, f))


def test_edges():
    assert precision_recall_f1([1, 0], [0, 0]) == (0, 0, 0, 1)
    assert precision_recall_f1([0, 0], [1, 0]) == (0, 0, 0, 0)
    assert precision_recall_f1([1, 1], [1, 1]) == (1, 1, 1, 2)
    with pytest.raises(ValueError):
        precision_recall_f1([1], [1, 0])
