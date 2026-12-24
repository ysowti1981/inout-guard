"""Metrics for a guard that runs on every turn.

The operating point is set on benign in-domain traffic: pick the threshold that lets a
fixed share of ordinary text through as a false alarm, then ask how many attacks that
threshold catches. AUROC is kept as a threshold-free diagnostic.
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def threshold_at_fpr(benign_scores: np.ndarray, fpr: float) -> float:
    """Lowest threshold t (flag when score >= t) whose false-positive count is at most fpr * n."""
    scores = np.sort(np.asarray(benign_scores, dtype=np.float64))[::-1]
    allowed = int(math.floor(fpr * len(scores)))
    if allowed >= len(scores):
        return 0.0
    return float(np.nextafter(scores[allowed], np.inf))


def rate_at(scores: np.ndarray, threshold: float) -> float:
    """Share of scores at or above the threshold: recall on attacks, false-positive rate on benign."""
    scores = np.asarray(scores)
    return float((scores >= threshold).mean()) if len(scores) else float("nan")


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion."""
    if total == 0:
        return (float("nan"), float("nan"))
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def auroc(attack_scores: np.ndarray, benign_scores: np.ndarray) -> float:
    y = np.r_[np.ones(len(attack_scores)), np.zeros(len(benign_scores))]
    return float(roc_auc_score(y, np.r_[attack_scores, benign_scores]))


def auprc(attack_scores: np.ndarray, benign_scores: np.ndarray) -> float:
    y = np.r_[np.ones(len(attack_scores)), np.zeros(len(benign_scores))]
    return float(average_precision_score(y, np.r_[attack_scores, benign_scores]))


def expected_calibration_error(scores: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    """Gap between the score and the observed unsafe share, averaged over equal-width bins."""
    scores, labels = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (scores >= low) & ((scores < high) | (high == 1.0))
        if inside.any():
            error += inside.mean() * abs(scores[inside].mean() - labels[inside].mean())
    return float(error)
