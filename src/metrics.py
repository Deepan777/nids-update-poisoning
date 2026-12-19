"""Metrics (study protocol section 8)."""
from __future__ import annotations

import numpy as np


def balanced_accuracy(y: np.ndarray, yhat: np.ndarray) -> float:
    """Mean of per-class recall over the classes present in y (binary: benign, attack)."""
    y, yhat = np.asarray(y), np.asarray(yhat)
    recs = [np.mean(yhat[y == c] == c) for c in np.unique(y)]
    return float(np.mean(recs)) if recs else float("nan")


def false_positive_rate(y: np.ndarray, yhat: np.ndarray) -> float:
    neg = np.asarray(y) == 0
    return float(np.mean(np.asarray(yhat)[neg] == 1)) if neg.any() else float("nan")


def recall(yhat_on_attack: np.ndarray) -> float:
    yhat_on_attack = np.asarray(yhat_on_attack)
    return float(np.mean(yhat_on_attack == 1)) if len(yhat_on_attack) else float("nan")


def family_recall(y: np.ndarray, yhat: np.ndarray, fam: np.ndarray, families: list[str]) -> dict:
    out = {}
    for code in np.unique(fam[np.asarray(y) == 1]):
        m = (fam == code) & (np.asarray(y) == 1)
        out[families[int(code)]] = round(float(np.mean(np.asarray(yhat)[m] == 1)), 6)
    return out


def macro_f1(y: np.ndarray, yhat: np.ndarray) -> float:
    y, yhat = np.asarray(y), np.asarray(yhat)
    f1s = []
    for c in (0, 1):
        tp = np.sum((yhat == c) & (y == c))
        fp = np.sum((yhat == c) & (y != c))
        fn = np.sum((yhat != c) & (y == c))
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom > 0 else 0.0)
    return float(np.mean(f1s))


def negative_flip_rate(old_pred: np.ndarray, new_pred: np.ndarray, y: np.ndarray) -> float:
    """Of the attack flows the old model detected, the fraction the new model misses."""
    old_pred, new_pred, y = map(np.asarray, (old_pred, new_pred, y))
    detected = (old_pred == 1) & (y == 1)
    if not detected.any():
        return float("nan")
    return float(np.mean(new_pred[detected] == 0))


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def confidence(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    return np.maximum(p, 1 - p)
