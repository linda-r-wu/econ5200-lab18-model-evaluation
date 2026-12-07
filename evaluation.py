"""Model evaluation in which every comparison of two models comes with a paired interval (ECON 5200 Lab 18).

A score from one test set invites a ranking the data may not support. Two models scored on the same
rows are compared by an interval on their gap, resampled in pairs, not by two separate intervals.
"""
import numpy as np
import pandas as pd

RANDOM_STATE = 42          # the default seed for every bootstrap


def metric_interval(y_true, y_prob, metric_fn, boots: int = 1000, seed: int = RANDOM_STATE) -> tuple:
    """The metric on all rows, and a 95% percentile bootstrap interval for it."""
    gen = np.random.default_rng(seed)
    n = len(y_true)
    values = []
    for _ in range(boots):
        rows = gen.integers(0, n, n)
        values.append(metric_fn(y_true[rows], y_prob[rows]))
    low, high = np.percentile(values, [2.5, 97.5])
    return metric_fn(y_true, y_prob), low, high


def net_benefit(y_true, y_prob, t: float) -> float:
    """True positives per row, minus false positives per row at the exchange rate t / (1 - t)."""
    flag = y_prob >= t
    n = len(y_true)
    return np.sum(flag & (y_true == 1)) / n - np.sum(flag & (y_true == 0)) / n * t / (1 - t)


def gap_report(y_true, prob_a, prob_b, metric_fns: dict, boots: int = 1000,
               seed: int = RANDOM_STATE) -> pd.DataFrame:
    """One row per metric: each model's score, the gap a - b, and its paired 95% interval."""
    rows = []
    for metric, fn in metric_fns.items():
        gap, low, high = paired_gap(y_true, prob_a, prob_b, fn, boots, seed)
        rows.append({"metric": metric, "a": fn(y_true, prob_a), "b": fn(y_true, prob_b),
                     "gap": gap, "low": low, "high": high})
    return pd.DataFrame(rows).set_index("metric")


# Paste your paired_gap function from Write it yourself below this line, unchanged.

def paired_gap(y_true, prob_a, prob_b, metric_fn, boots=1000, seed=RANDOM_STATE):
    gen = np.random.default_rng(seed)
    n = len(y_true)
    gaps = []

    gap = metric_fn(y_true, prob_a) - metric_fn(y_true, prob_b)

    for _ in range(boots):
        rows = gen.integers(0, n, n)
        score_a = metric_fn(y_true[rows], prob_a[rows])
        score_b = metric_fn(y_true[rows], prob_b[rows])
        gaps.append(score_a - score_b)

    low, high = np.percentile(gaps, [2.5, 97.5])
    return gap, low, high
