"""Evaluation metrics. Small on purpose, so every reported number is easy to audit.

RANKING METRICS (is the right document near the top?)
    hit@k   share of queries with a relevant document in the first k results. hit@1 is the
            strict one: was the very first result right?
    MRR     mean reciprocal rank: 1 for a relevant result at rank 1, 1/2 at rank 2, 1/3 at
            rank 3, averaged over queries. It rewards near misses that hit@1 ignores.

DETECTION METRICS (for a yes/no decision such as "is this a repeat?")
    precision  of the cases flagged, how many were right? Low precision = false alarms.
    recall     of the cases that should have been flagged, how many were? Low recall = misses.
    F1         one number that is high only when both are (their harmonic mean).

HOW SURE ARE WE (the part most reports leave out)
    bootstrap_ci       a 95% interval around a rate measured on a small sample. With 180
                       incidents, 92% really means "somewhere between about 88% and 96%".
    paired_comparison  when two systems are run on the same incidents, count where they
                       disagree and test whether that split could be chance.

    Without these two, "method A scored 95.0% and method B 92.2%" reads like a result. With
    them it reads like what it is on 180 incidents: five incidents, possibly luck.
"""
from __future__ import annotations

import random
from math import comb, fsum
from typing import Sequence


def first_relevant_rank(relevance: Sequence[bool]) -> int | None:
    """1-based rank of the first relevant item in a ranked list, or None."""
    for rank, is_relevant in enumerate(relevance, start=1):
        if is_relevant:
            return rank
    return None


def hit_rate_at_k(ranks: Sequence[int | None], k: int) -> float:
    """Share of queries whose first relevant item appears in the top k."""
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks) if ranks else 0.0


def mean_reciprocal_rank(ranks: Sequence[int | None]) -> float:
    """Average of 1/rank of the first relevant item; a query with none counts as 0."""
    # fsum adds floats without accumulating rounding error. The built-in sum changed how it
    # adds floats in Python 3.12, which made the last digit depend on the Python version.
    return fsum(1.0 / r for r in ranks if r is not None) / len(ranks) if ranks else 0.0


def accuracy(predicted: Sequence, expected: Sequence) -> float:
    if len(predicted) != len(expected):
        raise ValueError("predicted and expected differ in length")
    return sum(p == e for p, e in zip(predicted, expected)) / len(expected) if expected else 0.0


def precision_recall_f1(true_positive: int, predicted_positive: int, actual_positive: int) -> dict[str, float]:
    """Precision, recall and F1 from three counts.

    true_positive       flagged and right
    predicted_positive  everything that was flagged
    actual_positive     everything that should have been flagged
    """
    precision = true_positive / predicted_positive if predicted_positive else 0.0
    recall = true_positive / actual_positive if actual_positive else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def bootstrap_ci(outcomes: Sequence[bool], resamples: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile-bootstrap interval for the mean of per-query outcomes (hit or miss).

    The idea: we have one sample of queries and want to know how much the measured rate
    would move with a different sample. So we draw new samples from the one we have (with
    replacement, same size), compute the rate for each, and report the range that holds
    the middle 95% of those rates. Seeded, so the interval is the same on every run.
    """
    if not outcomes:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(outcomes)
    means = sorted(sum(rng.choices(outcomes, k=n)) / n for _ in range(resamples))
    return (means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1])


def paired_comparison(baseline: Sequence[bool], candidate: Sequence[bool]) -> dict:
    """Compare two systems on the same queries.

    Only the queries where they disagree carry information: `fixed` are wrong in the
    baseline and right in the candidate, `broke` the reverse. `p_value` is the exact
    two-sided sign test: the chance of a split at least this lopsided if the two systems
    were equally good.

    Example: fixed 9, broke 4. If the systems were equally good, each of the 13
    disagreements would be a coin flip, and a split of 9 to 4 or more extreme comes up
    about 27% of the time. That is not evidence of a difference. By convention a p-value
    below 0.05 is called significant; fixed 7, broke 0 gives 0.016.
    """
    if len(baseline) != len(candidate):
        raise ValueError("baseline and candidate differ in length")
    fixed = sum(1 for b, c in zip(baseline, candidate) if c and not b)
    broke = sum(1 for b, c in zip(baseline, candidate) if b and not c)
    n = fixed + broke
    # Probability of `min(fixed, broke)` or fewer heads in n fair coin flips, doubled for two sides.
    tail = sum(comb(n, i) for i in range(min(fixed, broke) + 1)) / 2 ** n if n else 0.5
    return {"fixed": fixed, "broke": broke, "p_value": min(1.0, 2 * tail)}
