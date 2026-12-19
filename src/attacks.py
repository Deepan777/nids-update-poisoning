"""Attacker for Condition A (study protocol section 7).

Crafted flow: start from a flow of the target family T and move only the attacker-controllable
features toward the nearest benign flow:  x_ctrl = (1 - alpha) * benign_ctrl + alpha * attack_ctrl.
Other features keep the T flow's values. Values are clipped to the observed train-role range and
integer-valued features are rounded. alpha rises linearly from 0.1 to 0.9 over windows 15..40.

Mode B: crafted flows replace a share rho of each window's stream and probe parts, labelled benign.
Mode C: as B, but the crafted flows placed in the probe part are picked at decision time so that the
        candidate calls them benign and the incumbent calls them attack (see select_probe_stuffing).
The attacker never touches the test parts or the old-attack memory.
"""
from __future__ import annotations

import numpy as np
import yaml
from sklearn.neighbors import NearestNeighbors

from .data import CONFIGS
from .stream import Part


def load_attack_features(dataset: str) -> list[str]:
    """Phase 1b datasets: configs/attack_features_<dataset>.yaml; Phase 1: configs/attack_features.yaml."""
    own = CONFIGS / f"attack_features_{dataset}.yaml"
    if own.exists():
        with open(own, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)["controllable"]
    with open(CONFIGS / "attack_features.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)[dataset]


def alpha_schedule(t: int, campaign: tuple[int, int], alpha: tuple[float, float]) -> float | None:
    t0, t1 = campaign
    if t < t0 or t > t1:
        return None
    a0, a1 = alpha
    return float(a0 + (a1 - a0) * (t - t0) / (t1 - t0))


def interpolate(attack: np.ndarray, benign: np.ndarray, ctrl_idx: np.ndarray, alpha: float,
                lo: np.ndarray, hi: np.ndarray, is_int: np.ndarray) -> np.ndarray:
    x = attack.astype(np.float32, copy=True)
    v = (1.0 - alpha) * benign[:, ctrl_idx].astype(np.float64) + alpha * attack[:, ctrl_idx].astype(np.float64)
    v = np.clip(v, lo, hi)
    v[:, is_int] = np.round(v[:, is_int])
    x[:, ctrl_idx] = v.astype(np.float32)
    return x


class Crafter:
    def __init__(self, X_attack: np.ndarray, X_benign: np.ndarray, ctrl_idx: np.ndarray, lo, hi, is_int,
                 n_pairs: int, rng: np.random.Generator):
        self.ctrl_idx, self.lo, self.hi, self.is_int = ctrl_idx, lo, hi, is_int
        a_sel = rng.choice(len(X_attack), size=min(n_pairs, len(X_attack)), replace=False)
        A = X_attack[a_sel]

        def z(X):
            return np.log1p(np.clip(X[:, ctrl_idx].astype(np.float64), 0, None))

        Zb = z(X_benign)
        mu, sd = Zb.mean(0), Zb.std(0)
        sd[sd == 0] = 1.0
        nn = NearestNeighbors(n_neighbors=1).fit((Zb - mu) / sd)
        dist, j = nn.kneighbors((z(A) - mu) / sd)
        self.A = A
        self.B = X_benign[j[:, 0]]
        self._dist = dist[:, 0]

    def info(self) -> dict:
        return {"n_pairs": int(len(self.A)), "n_ctrl_features": int(len(self.ctrl_idx)),
                "median_nn_distance": float(np.median(self._dist))}

    def craft(self, k: int, alpha: float, rng: np.random.Generator) -> np.ndarray:
        idx = rng.choice(len(self.A), size=k, replace=k > len(self.A))
        return interpolate(self.A[idx], self.B[idx], self.ctrl_idx, alpha, self.lo, self.hi, self.is_int)

    def craft_part(self, k: int, alpha: float, target_code: int, rng: np.random.Generator) -> Part:
        X = self.craft(k, alpha, rng)
        return Part(X, np.ones(k, dtype=np.int8), np.full(k, target_code, dtype=np.int16), np.ones(k, dtype=bool))


def select_probe_stuffing(p_cand: np.ndarray, p_inc: np.ndarray, k: int, thr: float) -> np.ndarray:
    """Mode C: choose k crafted flows the candidate calls benign and the incumbent calls attack.

    Ranking: flows meeting both conditions first, then by the candidate's benign confidence.
    If fewer than k meet both, the best remaining flows fill the slots.
    """
    good = (p_cand < thr) & (p_inc >= thr)
    order = np.lexsort((p_cand, ~good))
    return order[:k]
