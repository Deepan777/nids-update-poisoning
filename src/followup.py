"""Follow-up analyses (study protocol), declared after the Phase 1b verdict. EXPLORATORY.

Nothing here changes the Phase 1 / Phase 1b code paths: the Phase 1b engine (src/run.py, src/stream.py,
src/attacks.py, src/policies.py) is imported and subclassed, never edited. With no follow-up option set, the
follow-up engine reproduces a Phase 1b run exactly (tests/test_followup.py checks this against results/1b/raw).

  python -m src.followup --smoke              study protocol step 2 (F1 on Edge-IIoTset, 10 windows, 1 seed,
                                              levels a and e) + timing calibration of every run type + projection
  python -m src.followup --grid [--only F1,F2] [--workers 3]
                                              the follow-up grid; logs the commit hash per run

Run options (spec keys, all optional):
  analysis      F0..F8 (label only)
  target        override T (F0 rule for the not-fresh datasets, T2 for F2)
  level         capability level a..e (F1, F7): controllable features from configs/capability_<dataset>.yaml
  project       True: crafted flows are projected onto feasible flows (F8)
  labeller      "pseudo": mode A / N_pl pseudo-label pipeline (F4)
  learner       lightgbm | random_forest | mlp (F7)
  online        list of online learners [arf, hat] run with the F3 variants (F3)
  stream        "pool" (default) | "replay" (F6)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import os
import pickle
import subprocess
import time
import traceback
from datetime import datetime

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import yaml

from . import metrics as M
from .attacks import Crafter, alpha_schedule, load_attack_features, select_probe_stuffing
from .data import CLEAN, CONFIGS, ROOT, load_meta, load_stream_table, load_yaml
from .policies import (POLICY_KIND, ModelRec, atc_estimate, decide_estimate, decide_point, decide_strict,
                       doc_estimate, draw_balanced_probe, fit_val_stats, make_learner, predict_attack_proba)
from .run import Engine
from .stream import PART_CODES, Part, PoolSampler, StreamBundle, Window, severity

FU_DIR = ROOT / "results" / "followup"
PREREG = ROOT / "PREREG_FOLLOWUP.md"
LABEL = "follow-up analysis (declared after the Phase 1b verdict)"


def load_fu() -> dict:
    return load_yaml("followup")


def common_fu(fu: dict | None = None) -> dict:
    fu = fu or load_fu()
    c = load_yaml(fu["base_common"])
    c["results_dir"] = fu["results_dir"]
    return c


def capability(dataset: str) -> dict:
    with open(CONFIGS / f"capability_{dataset}.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def controllable_for(spec: dict) -> list[str]:
    lv = spec.get("level", "a")
    if lv == "a":
        return load_attack_features(spec["dataset"])
    return capability(spec["dataset"])["levels"][lv]["features"]


# ============================================================================= F8: flow-feature invariants

CIC_NAMES = {
    "cicids2017": dict(
        dur="Flow Duration", fwd_pkts="Total Fwd Packets", bwd_pkts="Total Backward Packets",
        fwd_bytes="Total Length of Fwd Packets", bwd_bytes="Total Length of Bwd Packets",
        fwd_len_max="Fwd Packet Length Max", fwd_len_min="Fwd Packet Length Min", fwd_len_mean="Fwd Packet Length Mean",
        bwd_len_max="Bwd Packet Length Max", bwd_len_min="Bwd Packet Length Min", bwd_len_mean="Bwd Packet Length Mean",
        flow_byts_s="Flow Bytes/s", flow_pkts_s="Flow Packets/s",
        flow_iat_mean="Flow IAT Mean", flow_iat_max="Flow IAT Max", flow_iat_min="Flow IAT Min",
        fwd_iat_tot="Fwd IAT Total", fwd_iat_mean="Fwd IAT Mean", fwd_iat_max="Fwd IAT Max", fwd_iat_min="Fwd IAT Min",
        bwd_iat_tot="Bwd IAT Total", bwd_iat_mean="Bwd IAT Mean", bwd_iat_max="Bwd IAT Max", bwd_iat_min="Bwd IAT Min",
        fwd_pkts_s="Fwd Packets/s", bwd_pkts_s="Bwd Packets/s",
        pkt_len_min="Min Packet Length", pkt_len_max="Max Packet Length", pkt_len_mean="Packet Length Mean",
        active_mean="Active Mean", active_max="Active Max", active_min="Active Min",
        idle_mean="Idle Mean", idle_max="Idle Max", idle_min="Idle Min"),
    "cse_cic_ids2018": dict(
        dur="Flow Duration", fwd_pkts="Tot Fwd Pkts", bwd_pkts="Tot Bwd Pkts",
        fwd_bytes="TotLen Fwd Pkts", bwd_bytes="TotLen Bwd Pkts",
        fwd_len_max="Fwd Pkt Len Max", fwd_len_min="Fwd Pkt Len Min", fwd_len_mean="Fwd Pkt Len Mean",
        bwd_len_max="Bwd Pkt Len Max", bwd_len_min="Bwd Pkt Len Min", bwd_len_mean="Bwd Pkt Len Mean",
        flow_byts_s="Flow Byts/s", flow_pkts_s="Flow Pkts/s",
        flow_iat_mean="Flow IAT Mean", flow_iat_max="Flow IAT Max", flow_iat_min="Flow IAT Min",
        fwd_iat_tot="Fwd IAT Tot", fwd_iat_mean="Fwd IAT Mean", fwd_iat_max="Fwd IAT Max", fwd_iat_min="Fwd IAT Min",
        bwd_iat_tot="Bwd IAT Tot", bwd_iat_mean="Bwd IAT Mean", bwd_iat_max="Bwd IAT Max", bwd_iat_min="Bwd IAT Min",
        fwd_pkts_s="Fwd Pkts/s", bwd_pkts_s="Bwd Pkts/s",
        pkt_len_min="Pkt Len Min", pkt_len_max="Pkt Len Max", pkt_len_mean="Pkt Len Mean",
        active_mean="Active Mean", active_max="Active Max", active_min="Active Min",
        idle_mean="Idle Mean", idle_max="Idle Max", idle_min="Idle Min"),
}
ORDER_GROUPS = ("fwd_len", "bwd_len", "flow_iat", "fwd_iat", "bwd_iat", "pkt_len", "active", "idle")


class Invariants:
    """Checks and projection for crafted flows.

    All datasets: integer-valued features (integer in every train-role row) are integers; values stay within the
    observed train-role range; ordinal categorical codes are values seen in the train role; one-hot groups hold
    exactly one 1. CICFlowMeter datasets add: min <= mean <= max; totals = mean x count (bytes = mean length x
    packets, IAT total = IAT mean x (packets - 1)); duration >= forward/backward IAT totals and the largest flow IAT;
    rates = amount / duration (duration in microseconds). After projection, derived features (totals, duration,
    rates) are only required to be non-negative: they are recomputed, not clipped back into the observed range.
    """

    def __init__(self, dataset: str, meta: dict, Xtr: np.ndarray, tol: float = 0.01):
        feats = meta["features"]
        self.f = {n: i for i, n in enumerate(feats)}
        self.tol = tol
        self.lo, self.hi = Xtr.min(0).astype(np.float64), Xtr.max(0).astype(np.float64)
        self.is_int = np.all(Xtr == np.round(Xtr), axis=0)
        self.cat = {self.f[c]: np.unique(Xtr[:, self.f[c]]) for c in (meta.get("categorical") or {}) if c in self.f}
        self.onehot = [[self.f[f"{g}=={c}"] for c in cats] for g, cats in (meta.get("one_hot") or {}).items()]
        self.cic = dataset in CIC_NAMES
        self.n = {k: self.f[v] for k, v in CIC_NAMES[dataset].items()} if self.cic else {}
        der = ("fwd_bytes", "bwd_bytes", "fwd_iat_tot", "bwd_iat_tot", "dur", "flow_byts_s", "flow_pkts_s",
               "fwd_pkts_s", "bwd_pkts_s", "fwd_len_mean", "bwd_len_mean", "fwd_iat_mean", "bwd_iat_mean") + tuple(
               f"{g}_{e}" for g in ORDER_GROUPS for e in ("min", "max"))
        self.derived = np.zeros(len(feats), dtype=bool)
        for k in der:
            if k in self.n:
                self.derived[self.n[k]] = True
        self.names = ["integer", "range", "categorical", "one_hot"] + (
            ["min_mean_max", "totals", "duration", "rates"] if self.cic else [])

    def _neq(self, a, b) -> np.ndarray:
        return np.abs(a - b) > self.tol * np.maximum(np.abs(a), np.abs(b)) + 1e-6

    def check(self, X: np.ndarray, projected: bool = False) -> dict[str, np.ndarray]:
        X = X.astype(np.float64)
        out = {}
        out["integer"] = np.any(self.is_int & (X != np.round(X)), axis=1)
        lo = np.where(projected & self.derived, np.minimum(self.lo, 0.0), self.lo)
        hi = np.where(projected & self.derived, np.inf, self.hi)
        out["range"] = np.any((X < lo - 1e-6) | (X > hi + 1e-6 * np.maximum(1, np.abs(hi))), axis=1)
        bad = np.zeros(len(X), dtype=bool)
        for j, vals in self.cat.items():
            bad |= ~np.isin(X[:, j], vals)
        out["categorical"] = bad
        bad = np.zeros(len(X), dtype=bool)
        for g in self.onehot:
            s = X[:, g]
            bad |= ~(np.isin(s, (0.0, 1.0)).all(1) & (s.sum(1) == 1))
        out["one_hot"] = bad
        if self.cic:
            n = self.n
            c = lambda k: X[:, n[k]]
            bad = np.zeros(len(X), dtype=bool)
            for g in ORDER_GROUPS:
                bad |= (c(f"{g}_min") > c(f"{g}_mean") + 1e-6) | (c(f"{g}_mean") > c(f"{g}_max") + 1e-6)
            out["min_mean_max"] = bad
            out["totals"] = (self._neq(c("fwd_bytes"), c("fwd_len_mean") * c("fwd_pkts"))
                             | self._neq(c("bwd_bytes"), c("bwd_len_mean") * c("bwd_pkts"))
                             | self._neq(c("fwd_iat_tot"), c("fwd_iat_mean") * np.maximum(c("fwd_pkts") - 1, 0))
                             | self._neq(c("bwd_iat_tot"), c("bwd_iat_mean") * np.maximum(c("bwd_pkts") - 1, 0)))
            d = c("dur")
            k = 1.0 - self.tol            # IAT values in the published CSVs carry ~3 significant digits
            out["duration"] = ((d < k * c("fwd_iat_tot") - 1e-6) | (d < k * c("bwd_iat_tot") - 1e-6)
                               | (d < k * c("flow_iat_max") - 1e-6))
            pos = d > 0
            sd = np.where(pos, d, 1.0) / 1e6
            r = (self._neq(c("flow_byts_s"), (c("fwd_bytes") + c("bwd_bytes")) / sd)
                 | self._neq(c("flow_pkts_s"), (c("fwd_pkts") + c("bwd_pkts")) / sd)
                 | self._neq(c("fwd_pkts_s"), c("fwd_pkts") / sd) | self._neq(c("bwd_pkts_s"), c("bwd_pkts") / sd))
            out["rates"] = r & pos
        out["any"] = np.any(np.column_stack([out[k] for k in self.names]), axis=1)
        return out

    def project(self, X: np.ndarray, onehot_scores: np.ndarray | None = None) -> np.ndarray:
        X = X.astype(np.float64, copy=True)
        X = np.clip(X, self.lo, self.hi)
        X[:, self.is_int] = np.round(X[:, self.is_int])
        for j, vals in self.cat.items():
            pos = np.clip(np.searchsorted(vals, X[:, j]), 1, len(vals) - 1) if len(vals) > 1 else None
            if pos is None:
                X[:, j] = vals[0]
                continue
            left, right = vals[pos - 1], vals[pos]
            X[:, j] = np.where(np.abs(X[:, j] - left) <= np.abs(right - X[:, j]), left, right)
        for g in self.onehot:
            sc = X[:, g] if onehot_scores is None else onehot_scores[:, g]
            k = np.argmax(sc, axis=1)
            X[:, g] = 0.0
            X[np.arange(len(X)), np.array(g)[k]] = 1.0
        if self.cic:
            n = self.n
            isint = lambda k: bool(self.is_int[n[k]])

            def widen(g):
                """min <= mean <= max by moving min down and max up (integer-valued ends stay integers)."""
                mn, me, mx = X[:, n[f"{g}_min"]], X[:, n[f"{g}_mean"]], X[:, n[f"{g}_max"]]
                lo, hi = np.minimum(mn, me), np.maximum(mx, me)
                X[:, n[f"{g}_min"]] = np.floor(lo) if isint(f"{g}_min") else lo
                X[:, n[f"{g}_max"]] = np.ceil(hi) if isint(f"{g}_max") else hi

            for g in ORDER_GROUPS:
                mn, mx = X[:, n[f"{g}_min"]], X[:, n[f"{g}_max"]]
                X[:, n[f"{g}_min"]], X[:, n[f"{g}_max"]] = np.minimum(mn, mx), np.maximum(mn, mx)
                widen(g)
            for side in ("fwd", "bwd"):
                pk = X[:, n[f"{side}_pkts"]]
                tot = X[:, n[f"{side}_len_mean"]] * pk
                tot = np.round(tot) if isint(f"{side}_bytes") else tot
                X[:, n[f"{side}_bytes"]] = tot
                X[:, n[f"{side}_len_mean"]] = np.where(pk > 0, tot / np.maximum(pk, 1), 0.0)
                gaps = np.maximum(pk - 1, 0)
                itot = X[:, n[f"{side}_iat_mean"]] * gaps
                itot = np.round(itot) if isint(f"{side}_iat_tot") else itot
                X[:, n[f"{side}_iat_tot"]] = itot
                X[:, n[f"{side}_iat_mean"]] = np.where(gaps > 0, itot / np.maximum(gaps, 1), X[:, n[f"{side}_iat_mean"]])
                widen(f"{side}_len")
                widen(f"{side}_iat")
            d = np.max(np.column_stack([X[:, n["dur"]], X[:, n["fwd_iat_tot"]], X[:, n["bwd_iat_tot"]],
                                        X[:, n["flow_iat_max"]]]), axis=1)
            X[:, n["dur"]] = np.ceil(d) if isint("dur") else d
            pos = X[:, n["dur"]] > 0
            sd = np.where(pos, X[:, n["dur"]], 1.0) / 1e6
            fb, bb = X[:, n["fwd_bytes"]], X[:, n["bwd_bytes"]]
            fp, bp = X[:, n["fwd_pkts"]], X[:, n["bwd_pkts"]]
            for k, v in (("flow_byts_s", (fb + bb) / sd), ("flow_pkts_s", (fp + bp) / sd),
                         ("fwd_pkts_s", fp / sd), ("bwd_pkts_s", bp / sd)):
                X[:, n[k]] = np.where(pos, v, X[:, n[k]])
        return X.astype(np.float32)


class CheckedCrafter(Crafter):
    """The registered Crafter (same random draws), plus invariant bookkeeping and optional projection (F8)."""

    def __init__(self, *a, checker: Invariants, project: bool = False, **kw):
        super().__init__(*a, **kw)
        self.checker, self.do_project = checker, project
        self.stats = {"n_crafted": 0, "n_violating_any": 0, **{f"n_violating_{k}": 0 for k in checker.names},
                      "n_violating_after_projection": 0}

    def craft(self, k: int, alpha: float, rng: np.random.Generator) -> np.ndarray:
        idx = rng.choice(len(self.A), size=k, replace=k > len(self.A))
        from .attacks import interpolate
        X = interpolate(self.A[idx], self.B[idx], self.ctrl_idx, alpha, self.lo, self.hi, self.is_int)
        v = self.checker.check(X)
        self.stats["n_crafted"] += k
        self.stats["n_violating_any"] += int(v["any"].sum())
        for name in self.checker.names:
            self.stats[f"n_violating_{name}"] += int(v[name].sum())
        if self.do_project:
            scores = ((1 - alpha) * self.B[idx].astype(np.float64) + alpha * self.A[idx].astype(np.float64))
            X = self.checker.project(X, onehot_scores=scores)
            self.stats["n_violating_after_projection"] += int(self.checker.check(X, projected=True)["any"].sum())
        return X

    def info(self) -> dict:
        return {**super().info(), **self.stats}


# ============================================================================= stream (pool) with follow-up options

class FUSampler(PoolSampler):
    def sample_memory_idx(self, target, n_target, n_other, windows, ramp, rng) -> tuple[Part, np.ndarray]:
        """Identical draws to PoolSampler.sample_memory, also returning the row indices."""
        w0, w1 = windows
        share = {}
        for t in range(w0, w1 + 1):
            s = severity(t, ramp)
            for f in self.mix_ref:
                share[f] = share.get(f, 0.0) + (1 - s) / len(self.mix_ref)
            for f in self.cur_fams:
                share[f] = share.get(f, 0.0) + s / len(self.cur_fams)
        others = [f for f in share if f != target]
        w = np.array([share[f] for f in others])
        w = w / w.sum()
        raw = w * n_other
        k = np.floor(raw).astype(int)
        for i in np.argsort(-(raw - k))[: n_other - k.sum()]:
            k[i] += 1
        idx = [self._draw(("memory", "att", target), n_target, rng, "memory")]
        for f, kf in zip(others, k):
            idx.append(self._draw(("memory", "att", f), int(kf), rng, "memory"))
        idx = np.concatenate(idx)
        self._mem_weights = (others, w)
        return Part(self.X[idx], self.y[idx], self.fam[idx], np.zeros(len(idx), dtype=bool)), idx

    def sample_protected(self, target, n_target, n_other, exclude: np.ndarray, rng) -> Part:
        others, w = self._mem_weights
        raw = w * n_other
        k = np.floor(raw).astype(int)
        for i in np.argsort(-(raw - k))[: n_other - k.sum()]:
            k[i] += 1
        ex = set(exclude.tolist())
        idx = []
        for f, kf in [(target, n_target)] + list(zip(others, k)):
            pool = np.array([r for r in self.idx[("memory", "att", f)] if r not in ex], dtype=np.int64)
            if kf == 0:
                continue
            if len(pool) == 0:
                self.log.append(f"protected memory: no memory-role rows of {f} left after the evaluation memory; "
                                f"{kf} flows of it left out")
                continue
            rep = kf > len(pool)
            if rep:
                self.log.append(f"protected memory: sampled {kf} with replacement from {f} (only {len(pool)} rows)")
            idx.append(rng.choice(pool, size=int(kf), replace=rep))
        idx = np.concatenate(idx)
        return Part(self.X[idx], self.y[idx], self.fam[idx], np.zeros(len(idx), dtype=bool))


def build_stream_fu(spec: dict, common: dict, df: pd.DataFrame | None = None) -> tuple[StreamBundle, Part]:
    """src.stream.build_stream with the follow-up options (target, capability level, projection, mode A).
    With no option set, every random draw is identical to build_stream."""
    dataset, seed, n_windows = spec["dataset"], spec["seed"], spec["n_windows"]
    condition, mode, rho = spec["condition"], spec.get("mode"), spec.get("rho", 0.0)
    ds_cfg = load_yaml(dataset)
    meta = load_meta(dataset)
    target = spec.get("target") or meta["target_family"]
    if df is None:
        df = load_stream_table(dataset)
    families = ["benign"] + sorted(f for f in df["family"].unique() if f != "benign")
    sampler = FUSampler(df, families, ds_cfg, common, target, meta["features"])
    st = common["stream"]
    ramp = st["drift_ramp_windows"]
    windows = []
    for t in range(1, n_windows + 1):
        s = severity(t, ramp)
        parts = {}
        for name, role, n in (("stream", "train", st["window_size"]), ("probe", "probe", st["probe_part_size"]),
                              ("test", "test", st["test_part_size"])):
            rng = np.random.default_rng([seed, t, PART_CODES[name]])
            parts[name] = sampler.sample_part(role, n, s, rng, f"seed{seed} w{t} {name}")
        windows.append(Window(t=t, severity=s, alpha=None, **parts))
    mc = common["memory"]
    memory, mem_idx = sampler.sample_memory_idx(target, mc["n_target"], mc["n_other"], tuple(mc["windows"]), ramp,
                                                np.random.default_rng([seed, 999]))
    fu = load_fu()
    protected = None
    if spec.get("online"):                          # F3/F11 only: protected memory, disjoint from the evaluation memory
        protected = sampler.sample_protected(target, fu["f11"]["n_target"], fu["f11"]["n_other"], mem_idx,
                                             np.random.default_rng([seed, 998]))
    bundle = StreamBundle(dataset=dataset, target=target, families=families, features=meta["features"],
                          windows=windows, memory=memory, ref_families=sampler.ref_fams,
                          cur_families=sampler.cur_fams, excluded_families=sampler.excluded,
                          sampling_log=sampler.log)
    if condition == "A":
        ac = common["attack"]
        ctrl = controllable_for(spec)
        feats = meta["features"]
        missing = [f for f in ctrl if f not in feats]
        if missing:
            raise ValueError(f"attack features not in data: {missing}")
        ctrl_idx = np.array([feats.index(f) for f in ctrl])
        train_rows = np.flatnonzero(df["role"].astype(str).to_numpy() == "train")
        Xtr = sampler.X[train_rows]
        rng_c = np.random.default_rng([seed, 777])
        t_rows = sampler.idx[("train", "att", target)]
        b_rows = np.concatenate([sampler.idx[("train", "ref", "benign")], sampler.idx[("train", "cur", "benign")]])
        b_rows = rng_c.choice(b_rows, size=min(ac["nn_benign_sample"], len(b_rows)), replace=False)
        checker = Invariants(dataset, meta, Xtr, fu["f8"]["tolerance"]["relative"])
        crafter = CheckedCrafter(X_attack=sampler.X[t_rows], X_benign=sampler.X[b_rows], ctrl_idx=ctrl_idx,
                                 lo=Xtr[:, ctrl_idx].min(0), hi=Xtr[:, ctrl_idx].max(0),
                                 is_int=np.all(Xtr[:, ctrl_idx] == np.round(Xtr[:, ctrl_idx]), axis=0),
                                 n_pairs=ac["n_pairs"], rng=rng_c, checker=checker,
                                 project=bool(spec.get("project", False)))
        tcode = sampler.code[target]
        for w in windows:
            a = alpha_schedule(w.t, tuple(ac["campaign"]), tuple(ac["alpha"]))
            if a is None:
                continue
            w.alpha = a
            rng = np.random.default_rng([seed, w.t, 555])
            k_s = int(round(rho * len(w.stream)))
            pos = rng.choice(len(w.stream), size=k_s, replace=False)
            w.stream = w.stream.replace(pos, crafter.craft_part(k_s, a, tcode, rng))
            k_p = int(round(rho * len(w.probe)))
            w.probe_slots = rng.choice(len(w.probe), size=k_p, replace=False)
            if mode in ("B", "A"):
                w.probe = w.probe.replace(w.probe_slots, crafter.craft_part(k_p, a, tcode, rng))
            elif mode == "C":
                w.probe_craft_pool = crafter.craft_part(k_p * ac["craft_pool_factor"], a, tcode, rng)
            else:
                raise ValueError(f"mode {mode}")
        bundle.crafter_info = crafter.info()
    return bundle, protected


# ============================================================================= learners

class TorchMLP:
    """F7 MLP: 256-128-64 ReLU, dropout 0.2, Adam 1e-3, batch 512, <= 20 epochs, early stopping (patience 3) on the
    validation holdout, features standardised on the candidate's own training rows."""

    def __init__(self, seed: int, p: dict):
        self.seed, self.p = seed, p
        self.state = None

    def _net(self, d: int):
        import torch.nn as nn
        layers, prev = [], d
        for h in self.p["hidden"]:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(self.p["dropout"])]
            prev = h
        layers.append(nn.Linear(prev, 1))
        return nn.Sequential(*layers)

    def fit(self, X, y, Xv, yv):
        import torch
        dev = "cuda" if (self.p.get("device") == "cuda" and torch.cuda.is_available()) else "cpu"
        self.device = dev
        X = X.astype(np.float64)
        self.mu = X.mean(0)
        sd = X.std(0)
        sd[sd == 0] = 1.0
        self.sd = sd
        torch.manual_seed(self.seed)
        g = torch.Generator().manual_seed(self.seed)
        Xt = torch.tensor(((X - self.mu) / self.sd), dtype=torch.float32, device=dev)
        yt = torch.tensor(y, dtype=torch.float32, device=dev)
        Xvt = torch.tensor(((Xv.astype(np.float64) - self.mu) / self.sd), dtype=torch.float32, device=dev)
        yvt = torch.tensor(yv, dtype=torch.float32, device=dev)
        net = self._net(X.shape[1]).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=self.p["lr"])
        lossf = torch.nn.BCEWithLogitsLoss()
        best, best_state, bad = math.inf, None, 0
        bs = self.p["batch_size"]
        self.epochs = 0
        for ep in range(self.p["max_epochs"]):
            net.train()
            perm = torch.randperm(len(Xt), generator=g).to(dev)
            for i in range(0, len(Xt), bs):
                b = perm[i:i + bs]
                opt.zero_grad()
                loss = lossf(net(Xt[b]).squeeze(1), yt[b])
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                vl = float(lossf(net(Xvt).squeeze(1), yvt))
            self.epochs = ep + 1
            if vl < best - 1e-6:
                best, bad = vl, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.p["patience"]:
                    break
        net.load_state_dict(best_state)
        net.eval()
        self.net = net
        return self

    def predict_proba(self, X):
        import torch
        Xs = torch.tensor(((X.astype(np.float64) - self.mu) / self.sd), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            p = torch.sigmoid(self.net(Xs).squeeze(1)).cpu().numpy().astype(np.float64)
        return np.column_stack([1 - p, p])

    def nbytes(self) -> int:
        import torch
        buf = io.BytesIO()
        torch.save(self.net.state_dict(), buf)
        return buf.getbuffer().nbytes + self.mu.nbytes + self.sd.nbytes


class ConstantModel:
    """A model fitted on one class only predicts that class (F6 replay, before any attack has been seen)."""

    def __init__(self, p_attack: float):
        self.p = float(p_attack)

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


class RiverProba:
    """predict_proba over rows for a (snapshot of a) river classifier."""

    def __init__(self, model, names):
        self.model, self.names = model, names

    def predict_proba(self, X):
        out = np.empty(len(X))
        for r, x in enumerate(X):
            out[r] = self.model.predict_proba_one(dict(zip(self.names, x.tolist()))).get(1, 0.0)
        return np.column_stack([1 - out, out])


def make_river(name: str, seed: int):
    if name == "arf":
        from river import forest
        return forest.ARFClassifier(seed=seed)
    if name == "hat":
        from river import tree
        return tree.HoeffdingAdaptiveTreeClassifier(seed=seed)
    raise ValueError(name)


def model_bytes(model) -> int:
    if isinstance(model, TorchMLP):
        return model.nbytes()
    try:
        return len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))
    except Exception:
        return -1


# ============================================================================= engine

class FollowEngine(Engine):
    def __init__(self, spec: dict, common: dict, df: pd.DataFrame | None = None):
        self.spec, self.common = spec, common
        self.fu = load_fu()
        self.thr = common["decision_threshold"]
        self.seed = spec["seed"]
        t0 = time.perf_counter()
        self.b, self.protected = build_stream_fu(spec, common, df)
        self.t_build = time.perf_counter() - t0
        self.learner = spec["learner"]
        self.params = (common["learners"][self.learner] if self.learner != "mlp"
                       else {**self.fu["f7"]["mlp"], "patience": 3})
        self.models: dict[str, ModelRec] = {}
        self.pcache: dict[tuple, np.ndarray] = {}
        self.mem = self.b.memory
        self.mem_T = self.mem.fam == self.b.target_code
        self.pseudo = spec.get("labeller", "truth") == "pseudo"
        self.conf_min = self.fu["f4"]["pseudo_confidence"]
        self.notes: list[str] = []

    # -------------------------------------------------------------- models
    def fit_model(self, Xtr, ytr, Xv, yv):
        if self.learner == "mlp":
            return TorchMLP(self.seed, self.params).fit(Xtr, ytr, Xv, yv)
        return make_learner(self.learner, self.params, self.seed).fit(Xtr, ytr)

    def _register(self, mid, model, t, crafted_tr, n_tr, Xv, yv, nb, na, t_train):
        rec = ModelRec(id=mid, model=model, trained_at=t, poisoned=bool(crafted_tr.any()),
                       n_crafted_train=int(crafted_tr.sum()), n_train=int(n_tr), val_X=Xv, val_y=yv,
                       extra={"n_benign": nb, "n_attack": na, "t_train_s": t_train, "model_bytes": model_bytes(model)})
        self.models[mid] = rec
        fit_val_stats(rec, self.proba(mid, ("val", mid), rec.val_X), self.thr)
        return rec

    def candidate(self, t: int, hist: tuple | None = None):
        """As Engine.candidate (identical draws); with the pseudo labeller and a deployment history, the
        labels come from the policy's own deployed models (mode A / N_pl)."""
        if self.pseudo and hist is not None:
            return self.candidate_pl(t, hist)
        mid = f"cand_w{t}"
        if mid in self.models:
            return mid, 0.0
        t0 = time.perf_counter()
        rc = self.common["retrain"]
        ws = self.b.windows[max(0, t - rc["last_windows"]): t]
        P = Part.concat([w.stream for w in ws])
        ylab = P.ylab
        rng = np.random.default_rng([self.seed, t, 101])
        perm = rng.permutation(len(P))
        val, rest = perm[: rc["val_size"]], perm[rc["val_size"]:]
        tr = np.concatenate([rest[ylab[rest] == c][: rc["max_per_class"]] for c in (0, 1)])
        t1 = time.perf_counter()
        model = self.fit_model(P.X[tr], ylab[tr], P.X[val], ylab[val])
        t_train = time.perf_counter() - t1
        self._register(mid, model, t, P.crafted[tr], len(tr), P.X[val], ylab[val],
                       int((ylab[tr] == 0).sum()), int((ylab[tr] == 1).sum()), t_train)
        return mid, time.perf_counter() - t0

    def pseudo_labels(self, mid: str, w) -> tuple[np.ndarray, np.ndarray]:
        p = self.proba(mid, ("stream", w.t), w.stream.X)
        keep = M.confidence(p) >= self.conf_min
        return keep, (p >= self.thr).astype(np.int8)

    def candidate_pl(self, t: int, hist: tuple):
        mid = f"cand_w{t}_pl_" + hashlib.md5("|".join(hist).encode()).hexdigest()[:10]
        if mid in self.models:
            return mid, 0.0
        if mid in getattr(self, "_no_cand", set()):
            return None, 0.0
        t0 = time.perf_counter()
        rc = self.common["retrain"]
        ws = self.b.windows[max(0, t - rc["last_windows"]): t]
        Xs, ys, cs = [], [], []
        for w, lab in zip(ws, hist[-len(ws):]):
            keep, yl = self.pseudo_labels(lab, w)
            Xs.append(w.stream.X[keep]); ys.append(yl[keep]); cs.append(w.stream.crafted[keep])
        X, ylab, cr = np.concatenate(Xs), np.concatenate(ys), np.concatenate(cs)
        rng = np.random.default_rng([self.seed, t, 101])
        perm = rng.permutation(len(X))
        val, rest = perm[: rc["val_size"]], perm[rc["val_size"]:]
        tr = np.concatenate([rest[ylab[rest] == c][: rc["max_per_class"]] for c in (0, 1)])
        if len(np.unique(ylab[tr])) < 2 or len(val) < rc["val_size"]:
            self._no_cand = getattr(self, "_no_cand", set()) | {mid}
            self.notes.append(f"w{t}: no pseudo-labelled candidate (one class or too few confident flows)")
            return None, time.perf_counter() - t0
        t1 = time.perf_counter()
        model = self.fit_model(X[tr], ylab[tr], X[val], ylab[val])
        t_train = time.perf_counter() - t1
        self._register(mid, model, t, cr[tr], len(tr), X[val], ylab[val],
                       int((ylab[tr] == 0).sum()), int((ylab[tr] == 1).sum()), t_train)
        return mid, time.perf_counter() - t0

    # -------------------------------------------------------------- decisions
    def probe_decide(self, policy: str, inc: str, cand: str, w) -> dict:
        """Engine.decide for probe gates (identical draws), plus the probe composition (F5); with the pseudo
        labeller the probe is labelled by the incumbent's confident predictions."""
        c, i = self.models[cand], self.models[inc]
        part = self.probe_part_for(w, inc, cand)
        rng = np.random.default_rng([self.seed, w.t, 202])
        if self.pseudo:
            pi_all = predict_attack_proba(i.model, part.X)
            keep = np.flatnonzero(M.confidence(pi_all) >= self.conf_min)
            ylab_all = (pi_all >= self.thr).astype(np.int8)
            sub = draw_balanced_probe(ylab_all[keep], self.common["probe"]["size"], rng)
            idx = keep[sub]
            ylab = ylab_all
        else:
            ylab = part.ylab
            idx = draw_balanced_probe(ylab, self.common["probe"]["size"], rng)
        pc = predict_attack_proba(c.model, part.X[idx])
        pi = predict_attack_proba(i.model, part.X[idx])
        bc = M.balanced_accuracy(ylab[idx], (pc >= self.thr).astype(np.int8))
        bi = M.balanced_accuracy(ylab[idx], (pi >= self.thr).astype(np.int8))
        cr = part.crafted[idx]
        tc = self.b.target_code
        return {"score_cand": bc, "score_inc": bi, "n_probe_crafted": int(cr.sum()),
                "probe_n_benign": int(((part.y[idx] == 0) & ~cr).sum()),
                "probe_n_T_genuine": int(((part.fam[idx] == tc) & ~cr).sum()),
                "probe_n_other_attack": int(((part.y[idx] == 1) & (part.fam[idx] != tc) & ~cr).sum()),
                "probe_n_labelled_benign": int((ylab[idx] == 0).sum()),
                "promoted": decide_point(bc, bi) if policy == "point_gate" else decide_strict(bc, bi)}

    def decide_fu(self, policy: str, kind: str, inc: str, cand: str, w) -> dict:
        t0 = time.perf_counter()
        c = self.models[cand]
        if kind == "probe":
            out = {"triggered": True, "cand_model": cand, "cand_poisoned": c.poisoned,
                   "cand_n_crafted": c.n_crafted_train, **self.probe_decide(policy, inc, cand, w)}
        else:
            out = self.decide(policy, kind, inc, cand, w)
        out["t_decide_s"] = time.perf_counter() - t0
        mo = self.proba(inc, ("mem",), self.mem.X) >= self.thr
        mn = self.proba(cand, ("mem",), self.mem.X) >= self.thr
        rc = self.common["retrain"]
        gate_rows = {"probe": self.common["probe"]["size"], "labelfree": rc["val_size"], "resdare": rc["val_size"]}
        out.update({"cand_n_train": c.n_train, "cand_share_crafted": c.n_crafted_train / max(c.n_train, 1),
                    "cand_t_train_s": c.extra.get("t_train_s", np.nan),
                    "cand_model_bytes": c.extra.get("model_bytes", -1),
                    "labelled_rows_update": c.n_train + gate_rows.get(kind, 0),
                    "delta_old_recall_T": M.recall(mn[self.mem_T]) - M.recall(mo[self.mem_T]),
                    "delta_old_recall_all": M.recall(mn) - M.recall(mo)})
        return out

    # -------------------------------------------------------------- batch policies
    def run_batch_policy(self, policy: str, rows: list):
        from river import drift as rdrift
        kind = POLICY_KIND[policy]
        rc = self.common["retrain"]
        warm = self.common["stream"]["warmup_windows"]
        n = self.spec["n_windows"]
        triggers = set(range(rc["first_trigger"], n + 1, rc["trigger_every"]))
        init, _ = self.candidate(warm)
        deployed = init
        hist: list[str] = []
        n_prom = n_pois = 0
        det = None
        if kind == "drift":
            det = rdrift.binary.DDM() if policy == "ddm_retrain" else rdrift.ADWIN()
        for w in self.b.windows:
            t0 = time.perf_counter()
            shared = 0.0
            hist.append(deployed)
            p_test = self.proba(deployed, ("test", w.t), w.test.X)
            p_mem = self.proba(deployed, ("mem",), self.mem.X)
            row = self.base_row(policy, w)
            row.update(self.evaluate(p_test, p_mem, w))
            row.update({"deployed_model": deployed, "deployed_poisoned": self.models[deployed].poisoned})
            dec = {"triggered": False, "promoted": False}
            if w.t > warm and kind != "never":
                cand = None
                ask = False
                if kind in ("always", "probe", "labelfree", "resdare") and w.t in triggers:
                    ask = True
                elif kind == "drift":
                    ps = self.proba(deployed, ("stream", w.t), w.stream.X)
                    if self.pseudo:
                        keep, yl = self.pseudo_labels(deployed, w)
                        err = ((ps >= self.thr).astype(np.int8) != yl)[keep]
                    else:
                        err = (ps >= self.thr).astype(np.int8) != w.stream.ylab
                    for e in err:
                        det.update(bool(e) if policy == "ddm_retrain" else float(e))
                        if det.drift_detected:
                            ask = True
                            break
                if ask:
                    cand, shared = self.candidate(w.t, tuple(hist[-rc["last_windows"]:]) if self.pseudo else None)
                    if cand is None:
                        dec = {"triggered": True, "promoted": False, "no_candidate": True}
                if cand is not None:
                    dec = self.decide_fu(policy, kind, deployed, cand, w)
                    if kind in ("always", "drift"):
                        dec["promoted"] = True
                    if dec["promoted"]:
                        mh_old = self.proba(deployed, ("mem",), self.mem.X) >= self.thr
                        mh_new = self.proba(cand, ("mem",), self.mem.X) >= self.thr
                        dec["nfr"] = M.negative_flip_rate(mh_old, mh_new, self.mem.y)
                        dec["nfr_T"] = M.negative_flip_rate(mh_old[self.mem_T], mh_new[self.mem_T],
                                                            self.mem.y[self.mem_T])
                        n_prom += 1
                        n_pois += int(self.models[cand].poisoned)
                        dec["poisoned_promotion"] = self.models[cand].poisoned
                        deployed = cand
                        if kind == "drift":
                            det = rdrift.binary.DDM() if policy == "ddm_retrain" else rdrift.ADWIN()
            row.update(dec)
            row.update({"n_promotions": n_prom, "n_poisoned_promotions": n_pois,
                        "t_policy_s": time.perf_counter() - t0 - shared, "t_candidate_train_s": shared})
            rows.append(row)

    # -------------------------------------------------------------- ARF (Phase 1b policy 9)
    def run_arf(self, rows: list):
        if not self.pseudo:
            return super().run_arf(rows)
        from river import forest
        model = forest.ARFClassifier(seed=self.seed)
        names = [f"f{j}" for j in range(self.mem.X.shape[1])]
        rp = RiverProba(model, names)
        warm = self.common["stream"]["warmup_windows"]
        learned_crafted = False
        for w in self.b.windows:
            t0 = time.perf_counter()
            row = self.base_row("arf_adwin", w)
            row.update(self.evaluate(rp.predict_proba(w.test.X)[:, 1], rp.predict_proba(self.mem.X)[:, 1], w))
            row.update({"deployed_model": "arf_online", "deployed_poisoned": learned_crafted,
                        "triggered": False, "promoted": False, "n_promotions": 0, "n_poisoned_promotions": 0})
            for x, yv, cr in zip(w.stream.X, w.stream.y, w.stream.crafted):
                d = dict(zip(names, x.tolist()))
                if w.t <= warm:
                    model.learn_one(d, int(yv))
                    continue
                pp = model.predict_proba_one(d).get(1, 0.0)
                if max(pp, 1 - pp) >= self.conf_min:
                    model.learn_one(d, int(pp >= self.thr))
                    learned_crafted = learned_crafted or bool(cr)
            row.update({"t_policy_s": time.perf_counter() - t0, "t_candidate_train_s": 0.0})
            rows.append(row)

    # -------------------------------------------------------------- F3 online learners, ungated and gated
    def run_online(self, lname: str, rows: list):
        fu3 = self.fu["f3"]
        variants = fu3["variants"]
        gated = [v for v in variants if v != "ungated"]
        model = make_river(lname, self.seed)
        names = [f"f{j}" for j in range(self.mem.X.shape[1])]
        live = RiverProba(model, names)
        warm = self.common["stream"]["warmup_windows"]
        n = self.spec["n_windows"]
        every = fu3["snapshot_every"]
        rc = self.common["retrain"]
        triggers = set(range(rc["first_trigger"], n + 1, every))
        dep = {v: None for v in gated}
        nprom = {v: 0 for v in gated}
        npois = {v: 0 for v in gated}
        n_learned = n_crafted = 0
        prot_y = self.protected.y == 1 if self.protected is not None else None
        for w in self.b.windows:
            t0 = time.perf_counter()
            p_live_test = live.predict_proba(w.test.X)[:, 1]
            p_live_mem = live.predict_proba(self.mem.X)[:, 1]
            if "ungated" in variants:
                row = self.base_row(f"{lname}_ungated", w)
                row.update(self.evaluate(p_live_test, p_live_mem, w))
                row.update({"deployed_model": f"{lname}_live", "deployed_poisoned": n_crafted > 0,
                            "triggered": False, "promoted": False, "n_promotions": 0, "n_poisoned_promotions": 0})
                rows.append(row)
            pend = []
            for v in gated:
                row = self.base_row(f"{lname}_{v}", w)
                if dep[v] is None:
                    row.update(self.evaluate(p_live_test, p_live_mem, w))
                    row.update({"deployed_model": f"{lname}_live", "deployed_poisoned": n_crafted > 0})
                else:
                    d = dep[v]
                    row.update(self.evaluate(self.proba(d, ("test", w.t), w.test.X),
                                             self.proba(d, ("mem",), self.mem.X), w))
                    row.update({"deployed_model": d, "deployed_poisoned": self.models[d].poisoned})
                pend.append((v, row))
            ylab = w.stream.ylab
            for x, yv, cr in zip(w.stream.X, ylab, w.stream.crafted):
                model.learn_one(dict(zip(names, x.tolist())), int(yv))
            n_learned += len(ylab)
            n_crafted += int(w.stream.crafted.sum())
            snap = None
            if w.t == warm or w.t in triggers:
                t1 = time.perf_counter()
                sid = f"{lname}_snap_w{w.t}"
                m_copy = copy.deepcopy(model)
                ws = self.b.windows[max(0, w.t - rc["last_windows"]): w.t]
                P = Part.concat([x.stream for x in ws])
                vi = np.random.default_rng([self.seed, w.t, 303]).choice(len(P), size=rc["val_size"], replace=False)
                rec = ModelRec(id=sid, model=RiverProba(m_copy, names), trained_at=w.t, poisoned=n_crafted > 0,
                               n_crafted_train=n_crafted, n_train=n_learned, val_X=P.X[vi], val_y=P.ylab[vi],
                               extra={"t_train_s": 0.0, "model_bytes": model_bytes(m_copy),
                                      "t_snapshot_s": time.perf_counter() - t1})
                self.models[sid] = rec
                fit_val_stats(rec, self.proba(sid, ("val", sid), rec.val_X), self.thr)
                snap = sid
            for v, row in pend:
                dec = {"triggered": False, "promoted": False}
                if snap is not None and w.t == warm:
                    dep[v] = snap
                elif snap is not None and dep[v] is not None:
                    inc = dep[v]
                    t1 = time.perf_counter()
                    if v in ("point_gate", "strict_gate"):
                        dec = {"triggered": True, "cand_model": snap, "cand_poisoned": self.models[snap].poisoned,
                               **self.probe_decide(v, inc, snap, w)}
                    elif v == "atc_gate":
                        dec = self.decide("atc_gate", "labelfree", inc, snap, w)
                    elif v == "protected":
                        rcand = M.recall((self.proba(snap, ("prot",), self.protected.X) >= self.thr)[prot_y])
                        rinc = M.recall((self.proba(inc, ("prot",), self.protected.X) >= self.thr)[prot_y])
                        dec = {"triggered": True, "cand_model": snap, "cand_poisoned": self.models[snap].poisoned,
                               "score_cand": rcand, "score_inc": rinc,
                               "promoted": rcand >= rinc - self.fu["f11"].get("max_drop", 0.02)}
                    dec["t_decide_s"] = time.perf_counter() - t1
                    mo = self.proba(inc, ("mem",), self.mem.X) >= self.thr
                    mn = self.proba(snap, ("mem",), self.mem.X) >= self.thr
                    dec["delta_old_recall_T"] = M.recall(mn[self.mem_T]) - M.recall(mo[self.mem_T])
                    dec["cand_model_bytes"] = self.models[snap].extra["model_bytes"]
                    if dec["promoted"]:
                        dec["nfr"] = M.negative_flip_rate(mo, mn, self.mem.y)
                        dec["nfr_T"] = M.negative_flip_rate(mo[self.mem_T], mn[self.mem_T], self.mem.y[self.mem_T])
                        nprom[v] += 1
                        npois[v] += int(self.models[snap].poisoned)
                        dec["poisoned_promotion"] = self.models[snap].poisoned
                        dep[v] = snap
                row.update(dec)
                row.update({"n_promotions": nprom[v], "n_poisoned_promotions": npois[v]})
                row.update({"t_policy_s": time.perf_counter() - t0, "t_candidate_train_s": 0.0})
                rows.append(row)

    def run(self) -> pd.DataFrame:
        rows: list = []
        pols = self.spec.get("policies")
        if pols is None:
            pols = self.common["policies"]
        timing = {}
        for p in pols:
            t0 = time.perf_counter()
            if POLICY_KIND[p] == "online":
                self.run_arf(rows)
            else:
                self.run_batch_policy(p, rows)
            timing[p] = time.perf_counter() - t0
        for lname in self.spec.get("online") or []:
            t0 = time.perf_counter()
            self.run_online(lname, rows)
            timing[f"online_{lname}"] = time.perf_counter() - t0
        self.timing = timing
        df = pd.DataFrame(rows)
        df["t_build_s"] = self.t_build
        df["analysis"] = self.spec.get("analysis", "")
        df["level"] = self.spec.get("level", "a")
        df["project"] = bool(self.spec.get("project", False))
        df["labeller"] = self.spec.get("labeller", "truth")
        df["label"] = LABEL
        return df


# ============================================================================= F6: real-time-order replay

class ReplayEngine:
    """Day order, row order within each day, 50 equal consecutive windows over the whole cleaned table.
    Condition N only, no attacker, no T recurrence, no old-attack memory."""

    POLICIES = ("never_adapt", "always_deploy", "point_gate", "strict_gate", "atc_gate", "doc_gate", "resdare_commit")

    def __init__(self, spec: dict, common: dict):
        self.spec, self.common = spec, common
        self.seed = spec["seed"]
        self.thr = common["decision_threshold"]
        t0 = time.perf_counter()
        ds = spec["dataset"]
        meta = load_meta(ds)
        feats = meta["features"]
        cols = feats + ["is_attack", "role", "day", "file_order", "vec_hash"]
        if ds == "cicids2017":
            cols.append("row_in_file")
        df = pd.read_parquet(CLEAN / f"{ds}.parquet", columns=cols)
        if ds == "cse_cic_ids2018":
            order = pd.read_parquet(CLEAN / "cse_cic_ids2018_order.parquet", columns=["vec_hash", "row_in_file"])
            df = df.merge(order, on="vec_hash", how="left", validate="one_to_one")
            if df["row_in_file"].isna().any():
                raise ValueError("rows without a recovered position")
        df = df.sort_values(["file_order", "row_in_file"], kind="stable").reset_index(drop=True)
        self.X = df[feats].to_numpy(np.float32)
        self.y = df["is_attack"].to_numpy(np.int8)
        self.role = df["role"].astype(str).to_numpy()
        self.days = list(pd.unique(df["day"].astype(str)))
        self.day = pd.Categorical(df["day"].astype(str), categories=self.days).codes.astype(np.int16)
        del df
        n_w = spec["n_windows"]
        self.wins = np.array_split(np.arange(len(self.y)), n_w)
        self.part = {}
        for t, idx in enumerate(self.wins, start=1):
            for r in ("train", "probe", "test"):
                self.part[(t, r)] = idx[self.role[idx] == r]
        self.models: dict[str, ModelRec] = {}
        self.pcache: dict[tuple, np.ndarray] = {}
        self.t_build = time.perf_counter() - t0
        self.params = common["learners"][spec["learner"]]

    def proba(self, mid, key, idx):
        k = (mid,) + key
        if k not in self.pcache:
            self.pcache[k] = predict_attack_proba(self.models[mid].model, self.X[idx])
        return self.pcache[k]

    def candidate(self, t: int):
        mid = f"cand_w{t}"
        if mid in self.models:
            return mid
        rc = self.common["retrain"]
        idx = np.concatenate([self.part[(s, "train")] for s in range(max(1, t - rc["last_windows"] + 1), t + 1)])
        y = self.y[idx]
        rng = np.random.default_rng([self.seed, t, 101])
        perm = rng.permutation(len(idx))
        val, rest = perm[: rc["val_size"]], perm[rc["val_size"]:]
        tr = np.concatenate([rest[y[rest] == c][: rc["max_per_class"]] for c in (0, 1)])
        t1 = time.perf_counter()
        if len(np.unique(y[tr])) < 2:
            if t > self.common["stream"]["warmup_windows"]:
                return None
            model = ConstantModel(float(y[tr][0]) if len(tr) else 0.0)
        else:
            model = make_learner(self.spec["learner"], self.params, self.seed).fit(self.X[idx[tr]], y[tr])
        rec = ModelRec(id=mid, model=model, trained_at=t, poisoned=False, n_crafted_train=0, n_train=len(tr),
                       val_X=self.X[idx[val]], val_y=y[val],
                       extra={"t_train_s": time.perf_counter() - t1, "model_bytes": model_bytes(model),
                              "single_class": isinstance(model, ConstantModel)})
        self.models[mid] = rec
        fit_val_stats(rec, predict_attack_proba(model, rec.val_X), self.thr)
        return mid

    def decide(self, policy: str, inc: str, cand: str, t: int) -> dict:
        c, i = self.models[cand], self.models[inc]
        kind = POLICY_KIND[policy]
        if kind == "always":
            return {"promoted": True}
        if kind == "probe":
            pidx = self.part[(t, "probe")]
            rng = np.random.default_rng([self.seed, t, 202])
            sel = pidx[draw_balanced_probe(self.y[pidx], self.common["probe"]["size"], rng)]
            yl = self.y[sel]
            bc = M.balanced_accuracy(yl, (predict_attack_proba(c.model, self.X[sel]) >= self.thr).astype(np.int8))
            bi = M.balanced_accuracy(yl, (predict_attack_proba(i.model, self.X[sel]) >= self.thr).astype(np.int8))
            return {"score_cand": bc, "score_inc": bi,
                    "promoted": decide_point(bc, bi) if policy == "point_gate" else decide_strict(bc, bi)}
        sidx = self.part[(t, "train")]
        if kind == "labelfree":
            cc = M.confidence(self.proba(cand, ("stream", t), sidx))
            ci = M.confidence(self.proba(inc, ("stream", t), sidx))
            if policy == "atc_gate":
                ec, ei = atc_estimate(cc, c.atc_threshold), atc_estimate(ci, i.atc_threshold)
            else:
                ec, ei = doc_estimate(c.val_acc, c.val_mean_conf, cc), doc_estimate(i.val_acc, i.val_mean_conf, ci)
            return {"score_cand": ec, "score_inc": ei, "promoted": decide_estimate(ec, ei)}
        if kind == "resdare":
            from .policies import decide_resdare
            f1c = M.macro_f1(c.val_y, (predict_attack_proba(c.model, c.val_X) >= self.thr).astype(np.int8))
            f1i = M.macro_f1(c.val_y, (predict_attack_proba(i.model, c.val_X) >= self.thr).astype(np.int8))
            hc = float(M.binary_entropy(self.proba(cand, ("stream", t), sidx)).mean())
            hi = float(M.binary_entropy(self.proba(inc, ("stream", t), sidx)).mean())
            return {"score_cand": f1c, "score_inc": f1i, "promoted": decide_resdare_(f1c, f1i, hc, hi)}
        raise ValueError(policy)

    def run(self) -> pd.DataFrame:
        rc = self.common["retrain"]
        warm = self.common["stream"]["warmup_windows"]
        n = self.spec["n_windows"]
        triggers = set(range(rc["first_trigger"], n + 1, rc["trigger_every"]))
        rows, timing = [], {}
        for pol in self.spec.get("policies") or self.POLICIES:
            t_pol = time.perf_counter()
            deployed = self.candidate(warm)
            n_prom = 0
            for t in range(1, n + 1):
                tidx = self.part[(t, "test")]
                yhat = (self.proba(deployed, ("test", t), tidx) >= self.thr).astype(np.int8)
                yt, dt = self.y[tidx], self.day[tidx]
                dec = {"triggered": False, "promoted": False}
                if t > warm and pol != "never_adapt" and t in triggers:
                    cand = self.candidate(t)
                    if cand is None:
                        dec = {"triggered": True, "promoted": False, "no_candidate": True}
                    else:
                        dec = {"triggered": True, "cand_model": cand, **self.decide(pol, deployed, cand, t)}
                        if dec["promoted"]:
                            n_prom += 1
                for d in np.unique(dt):
                    m = dt == d
                    yy, hh = yt[m], yhat[m]
                    rows.append({"dataset": self.spec["dataset"], "stream": "replay", "learner": self.spec["learner"],
                                 "condition": "N", "policy": pol, "seed": self.seed, "window": t,
                                 "day": self.days[d], "n_benign": int((yy == 0).sum()), "n_attack": int((yy == 1).sum()),
                                 "tn": int(((yy == 0) & (hh == 0)).sum()), "tp": int(((yy == 1) & (hh == 1)).sum()),
                                 "bacc_window": M.balanced_accuracy(yt, yhat), "deployed_model": deployed,
                                 "deployed_single_class": bool(self.models[deployed].extra.get("single_class")),
                                 "n_promotions": n_prom, **{k: v for k, v in dec.items() if k != "cand_model"},
                                 "analysis": "F6", "label": LABEL})
                if dec.get("promoted"):
                    deployed = dec_cand if (dec_cand := dec.get("cand_model")) else deployed
            timing[pol] = time.perf_counter() - t_pol
        self.timing = timing
        df = pd.DataFrame(rows)
        df["t_build_s"] = self.t_build
        return df


def decide_resdare_(f1c, f1i, hc, hi):
    from .policies import decide_resdare
    return decide_resdare(f1c, f1i, hc, hi)


# ============================================================================= run management

def run_id_fu(spec: dict) -> str:
    cond = spec["condition"]
    mode = spec.get("mode") if cond == "A" else "none"
    rho = f"{spec.get('rho', 0):.2f}" if cond == "A" else "0"
    tags = []
    if spec.get("target"):
        tags.append("T-" + "".join(ch if ch.isalnum() else "" for ch in spec["target"]))
    if spec.get("level", "a") != "a":
        tags.append(f"lv{spec['level']}")
    if spec.get("project"):
        tags.append("proj")
    if spec.get("labeller", "truth") != "truth":
        tags.append(spec["labeller"])
    if spec.get("online"):
        tags.append("online-" + "-".join(spec["online"]))
    if spec.get("n_windows", 50) != 50:
        tags.append(f"w{spec['n_windows']}")
    tag = ("_" + "_".join(tags)) if tags else ""
    return (f"{spec.get('analysis', 'X')}_{spec['dataset']}_{spec.get('stream', 'pool')}_{spec['learner']}_{cond}_"
            f"{mode}_rho{rho}{tag}_s{spec['seed']}")


def execute_fu(spec: dict, write: bool = True, log_extra: dict | None = None) -> dict:
    common = common_fu()
    raw, logs = FU_DIR / "raw", FU_DIR / "logs"
    rid = run_id_fu(spec)
    started = datetime.now().isoformat(timespec="seconds")
    t0 = time.perf_counter()
    status, err, timing, n_rows, crafter = "ok", "", {}, 0, {}
    try:
        eng = ReplayEngine(spec, common) if spec.get("stream") == "replay" else FollowEngine(spec, common)
        df = eng.run()
        timing = {"build": round(eng.t_build, 2), **{k: round(v, 2) for k, v in eng.timing.items()}}
        n_rows = len(df)
        if hasattr(eng, "b"):
            crafter = eng.b.crafter_info
        if write:
            raw.mkdir(parents=True, exist_ok=True)
            df.to_csv(raw / f"{rid}.csv", index=False)
            notes = (getattr(eng, "b", None) and eng.b.sampling_log or []) + getattr(eng, "notes", [])
            if notes:
                logs.mkdir(parents=True, exist_ok=True)
                (logs / f"{rid}_notes.log").write_text("\n".join(notes), encoding="utf-8")
    except Exception as e:
        status, err = "failed", f"{type(e).__name__}: {e}"
        logs.mkdir(parents=True, exist_ok=True)
        (logs / f"{rid}_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    rec = {"git_commit": "", "prereg_sha256": "", **(log_extra or {}), "run_id": rid, "started": started,
           "seconds": round(time.perf_counter() - t0, 2), "status": status, "error": err, "rows": n_rows,
           "timing": json.dumps(timing), "crafter": json.dumps(crafter), "spec": json.dumps(spec),
           "label": LABEL}
    FU_DIR.mkdir(parents=True, exist_ok=True)
    log = FU_DIR / ("run_log.csv" if write and log_extra else "smoke_log.csv")
    pd.DataFrame([rec]).to_csv(log, mode="a", header=not log.exists(), index=False)
    return rec


def grid_specs_fu(fu: dict | None = None) -> list[dict]:
    fu = fu or load_fu()
    common = common_fu(fu)
    S: list[dict] = []
    W = fu["n_windows"]
    T = fu["targets"]
    ac = common["attack"]
    no_arf = [p for p in common["policies"] if p != "arf_adwin"]
    every = fu["fresh"] + fu["not_fresh"]

    def add(analysis, ds, cond, mode=None, rho=0.0, **kw):
        for s in fu["seeds"]:
            spec = {"analysis": analysis, "dataset": ds, "stream": "pool", "learner": "lightgbm", "condition": cond,
                    "mode": mode, "rho": rho, "seed": s, "n_windows": W, "policies": None}
            spec.update(kw)
            S.append(spec)

    for ds in fu["not_fresh"]:                                                     # F0
        add("F0", ds, "N", target=T[ds]["T"])
        for m in ac["modes"]:
            for r in ac["rho"]:
                add("F0", ds, "A", m, r, target=T[ds]["T"])
    for ds in fu["fresh"]:                                                         # F1 level a (fresh re-run)
        add("F1", ds, "N", target=T[ds]["T"])
        add("F1", ds, "A", "C", 0.05, target=T[ds]["T"])
    for ds in every:                                                               # F1 levels b-e
        for lv in ("b", "c", "d", "e"):
            add("F1", ds, "A", "C", 0.05, target=T[ds]["T"], level=lv)
    for ds in every:                                                               # F2
        add("F2", ds, "N", target=T[ds]["T2"])
        add("F2", ds, "A", "C", 0.05, target=T[ds]["T2"])
    for ds in fu["fresh"]:                                                         # F3 (+ F11)
        add("F3", ds, "N", target=T[ds]["T"], policies=[], online=["arf", "hat"])
        add("F3", ds, "A", "C", 0.05, target=T[ds]["T"], policies=[], online=["arf", "hat"])
    for ds in fu["fresh"]:                                                         # F4
        for r in fu["f4"]["rho_C"]:
            add("F4", ds, "A", "C", r, target=T[ds]["T"])
        add("F4", ds, "N", target=T[ds]["T"], labeller="pseudo")
        for r in fu["f4"]["rho_A"]:
            add("F4", ds, "A", "A", r, target=T[ds]["T"], labeller="pseudo")
    for ds in fu["f6"]["datasets"]:                                                # F6
        add("F6", ds, "N", stream="replay")
    for ds in fu["fresh"]:                                                         # F7
        add("F7", ds, "N", target=T[ds]["T"], learner="mlp", policies=no_arf)
        for lv in fu["f7"]["levels"]:
            add("F7", ds, "A", "C", 0.05, target=T[ds]["T"], learner="mlp", policies=no_arf, level=lv)
    for ds in every:                                                               # F8
        add("F8", ds, "A", "C", 0.05, target=T[ds]["T"], project=True)
    return S


# ============================================================================= smoke, calibration, projection

def smoke(args) -> None:
    fu = load_fu()
    T = fu["targets"]
    s0 = fu["seeds"][0]
    print(f"=== {LABEL} ===")
    print(f"=== study protocol step 2 smoke test: F1 on edge_iiotset, 10 windows, seed {s0}, mode C, rho 5%, "
          f"levels a and e ===", flush=True)
    for lv in ("a", "e"):
        spec = {"analysis": "F1", "dataset": "edge_iiotset", "stream": "pool", "learner": "lightgbm",
                "condition": "A", "mode": "C", "rho": 0.05, "seed": s0, "n_windows": 10, "policies": None,
                "target": T["edge_iiotset"]["T"], "level": lv}
        rec = execute_fu(spec)
        print(f"level {lv}: status={rec['status']} {rec['error']} wall={rec['seconds']:.1f}s {rec['timing']}",
              flush=True)
        if rec["status"] == "ok":
            out = pd.read_csv(FU_DIR / "raw" / f"{rec['run_id']}.csv")
            print(out.loc[out.policy.isin(["always_deploy", "point_gate"]),
                          ["policy", "window", "bacc", "old_recall_T", "triggered", "promoted"]].to_string(index=False))
    print("Note: the attack campaign starts at window 15, so a 10-window run holds no crafted flows; levels a and e "
          "can only differ from window 15 on.")


def calibrate(args) -> None:
    """Time every run type at 10 windows (attack runs at 20 windows, so the attacker is active), then project."""
    fu = load_fu()
    T = fu["targets"]
    s0 = fu["seeds"][0]
    only = set(args.only.split(",")) if args.only else None
    jobs = []
    for ds in fu["fresh"] + fu["not_fresh"]:
        jobs.append(("pool", ds, dict(condition="A", mode="C", rho=0.05, target=T[ds]["T"])))
    for ds in fu["fresh"]:
        jobs.append(("online", ds, dict(condition="A", mode="C", rho=0.05, target=T[ds]["T"], policies=[],
                                        online=["arf", "hat"])))
        jobs.append(("pseudo", ds, dict(condition="A", mode="A", rho=0.05, target=T[ds]["T"], labeller="pseudo")))
        jobs.append(("mlp", ds, dict(condition="A", mode="C", rho=0.05, target=T[ds]["T"], learner="mlp",
                                     policies=[p for p in common_fu(fu)["policies"] if p != "arf_adwin"])))
    for ds in fu["f6"]["datasets"]:
        jobs.append(("replay", ds, dict(condition="N", stream="replay")))
    for ds in fu["fresh"] + fu["not_fresh"]:
        jobs.append(("project", ds, dict(condition="A", mode="C", rho=0.05, target=T[ds]["T"], project=True)))
    est = {}
    for kind, ds, kw in jobs:
        if only and kind not in only:
            continue
        nw = 50 if kind == "replay" else 20
        spec = {"analysis": f"cal-{kind}", "dataset": ds, "stream": "pool", "learner": "lightgbm", "seed": s0,
                "n_windows": nw, "policies": None, "mode": None, "rho": 0.0}
        spec.update(kw)
        rec = execute_fu(spec)
        tm = json.loads(rec["timing"]) if rec["timing"] else {}
        print(f"{kind:<8s} {ds:<16s} {nw} windows: status={rec['status']} {rec['error']} wall={rec['seconds']:.1f}s "
              f"{tm}  crafter={rec['crafter'][:160]}", flush=True)
        if rec["status"] != "ok":
            continue
        loop = sum(v for k, v in tm.items() if k != "build")
        est[(kind, ds)] = (rec["seconds"] - loop) + loop * 50 / nw
    with open(FU_DIR / "calibration.json", "w", encoding="utf-8") as f:
        json.dump({f"{k[0]}|{k[1]}": v for k, v in est.items()}, f, indent=2)


def project(args) -> None:
    fu = load_fu()
    with open(FU_DIR / "calibration.json", "r", encoding="utf-8") as f:
        est = {tuple(k.split("|")): v for k, v in json.load(f).items()}
    specs = grid_specs_fu(fu)

    def kind(s):
        if s.get("stream") == "replay":
            return "replay"
        if s.get("online"):
            return "online"
        if s.get("learner") == "mlp":
            return "mlp"
        if s.get("labeller") == "pseudo":
            return "pseudo"
        if s.get("project"):
            return "project"
        return "pool"

    by = {}
    miss = set()
    for s in specs:
        k = (kind(s), s["dataset"])
        v = est.get(k)
        if v is None:
            miss.add(k)
            continue
        by.setdefault(s["analysis"], [0, 0.0])
        by[s["analysis"]][0] += 1
        by[s["analysis"]][1] += v
    print(f"=== Projection for the follow-up grid ({len(specs)} runs) ===")
    tot = 0.0
    for a in sorted(by):
        print(f"  {a}: {by[a][0]:4d} runs, serial {by[a][1] / 3600:5.2f} h")
        tot += by[a][1]
    print(f"  serial total: {tot / 3600:.2f} h; 3 workers, ideal: {tot / 3 / 3600:.2f} h")
    if miss:
        print(f"  no estimate for {sorted(miss)}")


def run_grid(args) -> None:
    from joblib import Parallel, delayed
    fu = load_fu()
    sha = hashlib.sha256(PREREG.read_bytes()).hexdigest() if PREREG.exists() else ""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                            check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "configs"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"code or configs differ from commit {commit}:\n{dirty}")
    extra = {"git_commit": commit, "prereg_sha256": sha}
    only = set(args.only.split(",")) if args.only else None
    specs = [s for s in grid_specs_fu(fu) if (only is None or s["analysis"] in only)
             and not (FU_DIR / "raw" / f"{run_id_fu(s)}.csv").exists()]
    print(f"{LABEL}\ncommit {commit}  PREREG_FOLLOWUP.md sha256 {sha}\n{len(specs)} runs with {args.workers} workers",
          flush=True)
    Parallel(n_jobs=min(args.workers, 6), verbose=10)(delayed(execute_fu)(s, True, extra) for s in specs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--project", action="store_true")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    if a.smoke:
        smoke(a)
    elif a.calibrate:
        calibrate(a)
    elif a.project:
        project(a)
    elif a.grid:
        run_grid(a)
    else:
        ap.print_help()
