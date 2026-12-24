"""Precision, recall and F1 from scratch.

PROJECTS.md marks this module as "you write this". Tests check it against scikit-learn.
"""

from collections.abc import Sequence
from typing import NamedTuple


class Score(NamedTuple):
    precision: float
    recall: float
    f1: float
    support: int  # how many really were this type


def precision_recall_f1(truth: Sequence[int], guess: Sequence[int]) -> Score:
    """Score yes/no guesses.

    precision: of the ones we said yes to, how many were right?
    recall:    of the ones that really were yes, how many did we find?
    F1:        one number that is only high when both are high.
    When a question has no answer (we never said yes, or there were no real cases), it scores 0.
    """
    if len(truth) != len(guess):
        raise ValueError("truth and guess must have the same length")
    hits = false_alarms = misses = 0
    for t, g in zip(truth, guess, strict=True):
        if g and t:
            hits += 1
        elif g:
            false_alarms += 1
        elif t:
            misses += 1
    precision = hits / (hits + false_alarms) if hits + false_alarms else 0.0
    recall = hits / (hits + misses) if hits + misses else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return Score(precision, recall, f1, hits + misses)
