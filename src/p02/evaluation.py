"""Metrics, the threshold rule, the selection rule, and cohort bootstrap intervals."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .models import FAMILIES, PROTOCOL

SIMPLICITY_MARGIN = 0.01
RESAMPLES = 2000
METRICS = ("ap", "f1", "precision", "recall", "roc_auc", "accuracy")


def confusion(y, flagged):
    y, flagged = np.asarray(y).astype(bool), np.asarray(flagged).astype(bool)
    return {"tp": int((y & flagged).sum()), "fp": int((~y & flagged).sum()),
            "fn": int((y & ~flagged).sum()), "tn": int((~y & ~flagged).sum())}


def evaluate(y, scores, threshold):
    y, scores = np.asarray(y), np.asarray(scores)
    c = confusion(y, scores >= threshold)
    flagged = c["tp"] + c["fp"]
    return {
        "records": len(y), "y1": int(y.sum()), "positive_rate": float(y.mean()),
        "ap": float(average_precision_score(y, scores)), "roc_auc": float(roc_auc_score(y, scores)),
        "f1": 2 * c["tp"] / (2 * c["tp"] + c["fp"] + c["fn"]),
        "precision": c["tp"] / flagged if flagged else 0.0,
        "recall": c["tp"] / (c["tp"] + c["fn"]), "accuracy": (c["tp"] + c["tn"]) / len(y),
        "share_flagged": flagged / len(y), **c,
    }


def best_threshold(y, scores):
    """Observed score with the highest F1 for `score >= threshold`; ties go to the higher threshold."""
    y, scores = np.asarray(y), np.asarray(scores)
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    tp = np.cumsum(y[order])
    f1 = 2 * tp / (np.arange(1, len(y) + 1) + y.sum())
    last_of_value = np.append(ranked[1:] != ranked[:-1], True)
    f1 = np.where(last_of_value, f1, -1.0)
    return float(ranked[int(np.argmax(f1))])


def choose_family(scores):
    """`scores` maps family -> mean validation AP. Simplest family within the margin of the best."""
    best = max(scores.values())
    return next(f for f in FAMILIES if f in scores and scores[f] >= best - SIMPLICITY_MARGIN)


def bootstrap(y, cohorts, systems, pairs=(), seed=PROTOCOL["seeds"]["main"]):
    """95% percentile intervals from resampling whole cohorts.

    systems: name -> (scores, threshold). pairs: (a, b) names whose difference a - b is reported,
    computed on the same resamples.
    """
    y, cohorts = np.asarray(y), np.asarray(cohorts)
    members = [np.flatnonzero(cohorts == c) for c in np.unique(cohorts)]
    rng = np.random.default_rng(seed)
    draws = {name: {m: [] for m in METRICS} for name in systems}
    while len(next(iter(draws.values()))["ap"]) < RESAMPLES:
        rows = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        if not 0 < y[rows].sum() < len(rows):
            continue
        for name, (scores, threshold) in systems.items():
            result = evaluate(y[rows], np.asarray(scores)[rows], threshold)
            for metric in METRICS:
                draws[name][metric].append(result[metric])

    def interval(values):
        return [float(v) for v in np.percentile(values, [2.5, 97.5])]

    intervals = {name: {m: interval(v) for m, v in d.items()} for name, d in draws.items()}
    full = {name: evaluate(y, s, t) for name, (s, t) in systems.items()}
    differences = {
        f"{a} - {b}": {m: {"difference": full[a][m] - full[b][m],
                           "interval": interval(np.subtract(draws[a][m], draws[b][m]))} for m in METRICS}
        for a, b in pairs}
    return intervals, differences
