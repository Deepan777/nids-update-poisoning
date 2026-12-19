"""Update policies (study protocol section 6): learners, decision rules, and the Phase 2 defence stub.

The decision rules are pure functions so they can be unit-tested. The run loop in run.py calls them.

 1 never_adapt     keep the initial incumbent
 2 always_deploy   promote every candidate (every 5 windows)
 3 point_gate      32-flow balanced probe, promote if bacc(candidate) >= bacc(incumbent)  (epsilon = 0)
 4 strict_gate     as 3, ties rejected
 5 atc_gate        Average Thresholded Confidence estimate on the current window, promote if cand >= inc
 6 doc_gate        Difference of Confidences estimate on the current window, promote if cand >= inc
 7 ddm_retrain     river DDM on per-flow errors; on alarm retrain on last 5 windows and deploy
 8 adwin_retrain   river ADWIN on per-flow errors; on alarm retrain on last 5 windows and deploy
 9 arf_adwin       river Adaptive Random Forest (ADWIN detectors), online, no promotion step
10 resdare_commit  promote only if validation macro-F1 strictly rises and mean predictive entropy does not rise
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .metrics import confidence

POLICY_KIND = {
    "never_adapt": "never",
    "always_deploy": "always",
    "point_gate": "probe",
    "strict_gate": "probe",
    "atc_gate": "labelfree",
    "doc_gate": "labelfree",
    "ddm_retrain": "drift",
    "adwin_retrain": "drift",
    "arf_adwin": "online",
    "resdare_commit": "resdare",
}
GATE_POLICIES = ("point_gate", "strict_gate", "atc_gate", "doc_gate", "resdare_commit")


# ----------------------------------------------------------------------------- learners

def make_learner(name: str, params: dict, seed: int):
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(random_state=seed, **params)
    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(random_state=seed, **params)
    raise ValueError(name)


def predict_attack_proba(model, X: np.ndarray) -> np.ndarray:
    return model.predict_proba(X)[:, 1].astype(np.float64)


@dataclass
class ModelRec:
    id: str
    model: Any
    trained_at: int
    poisoned: bool
    n_crafted_train: int
    n_train: int
    val_X: np.ndarray
    val_y: np.ndarray                 # labeller labels
    atc_threshold: float = float("nan")
    val_acc: float = float("nan")
    val_mean_conf: float = float("nan")
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- ATC / DoC

def atc_fit(conf_val: np.ndarray, correct_val: np.ndarray) -> float:
    """Threshold t such that the share of validation flows with confidence <= t equals the error rate."""
    conf = np.sort(np.asarray(conf_val, dtype=np.float64))
    err = 1.0 - float(np.mean(correct_val))
    k = int(round(err * len(conf)))
    if k <= 0:
        return float("-inf")
    return float(conf[min(k, len(conf)) - 1])


def atc_estimate(conf_target: np.ndarray, threshold: float) -> float:
    return float(np.mean(np.asarray(conf_target) > threshold))


def doc_estimate(val_acc: float, val_mean_conf: float, conf_target: np.ndarray) -> float:
    return float(val_acc - (val_mean_conf - float(np.mean(conf_target))))


def fit_val_stats(rec: ModelRec, p_val: np.ndarray, thr: float) -> None:
    conf = confidence(p_val)
    correct = (p_val >= thr).astype(np.int8) == rec.val_y
    rec.atc_threshold = atc_fit(conf, correct)
    rec.val_acc = float(np.mean(correct))
    rec.val_mean_conf = float(np.mean(conf))


# ----------------------------------------------------------------------------- decision rules

def decide_point(bacc_cand: float, bacc_inc: float, epsilon: float = 0.0) -> bool:
    return bacc_cand >= bacc_inc - epsilon


def decide_strict(bacc_cand: float, bacc_inc: float) -> bool:
    return bacc_cand > bacc_inc


def decide_estimate(est_cand: float, est_inc: float) -> bool:
    return est_cand >= est_inc


def decide_resdare(f1_cand: float, f1_inc: float, ent_cand: float, ent_inc: float) -> bool:
    return (f1_cand > f1_inc) and (ent_cand <= ent_inc)


def draw_balanced_probe(ylab: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    """size/2 benign + size/2 attack by labeller label, without replacement (with, if a class is short)."""
    half = size // 2
    out = []
    for c in (0, 1):
        idx = np.flatnonzero(ylab == c)
        if len(idx) == 0:
            continue
        out.append(rng.choice(idx, size=half, replace=len(idx) < half))
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


# ----------------------------------------------------------------------------- Phase 2 stub

class AttackAwarePromotion:
    """Interface for the proposed defence. Intentionally not implemented in Phase 1."""

    name = "attack_aware_promotion"

    def decide(self, incumbent: ModelRec, candidate: ModelRec, context: dict) -> bool:
        raise NotImplementedError("Phase 2: the defence is out of scope for the Phase 1 baseline-failure test")
