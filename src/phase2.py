"""Phase 2: confirmatory round (study protocol, PREREG_PHASE2.md).

The follow-up engine (src/followup.py) is imported and subclassed, never edited. With every Phase 2 option off the
Phase 2 engine reproduces a stored follow-up run exactly (tests/test_phase2.py, control C3).

  python -m src.phase2 --stage-a [--workers 3]   Stage A: MLP tuning on clean data (Condition N, seeds 200-204)
  python -m src.phase2 --freeze                  choose the MLP-v2 configuration, write configs/mlp_v2_frozen.yaml
                                                 and results/phase2/tuning/TUNING.md
  python -m src.phase2 --smoke [--workers 3]     smoke test: one run of each Stage B type (seed 200), a repeated
                                                 full-length MLP-v2 run (bit-identical check), Stage B projection
  python -m src.phase2 --stage-b [--workers 3]   Stage B: the 320 confirmatory runs (seeds 110-129)

Phase 2 run options (spec keys, on top of the follow-up ones):
  learner            lightgbm | mlp2 | river (online-only runs)
  mlp_cfg            1..6 (Stage A grid) or "frozen" (configs/mlp_v2_frozen.yaml, per dataset)
  blind              True: draw the target-blind protected memory (`protected_blind`)
  model_seed_offset  N' placebo: learner seed = seed + offset; every stream draw keeps the run seed
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import math
import os
import subprocess
import time
import traceback
from datetime import datetime

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import yaml

from . import metrics as M
from .attacks import alpha_schedule
from .data import CONFIGS, ROOT, load_meta, load_stream_table, load_yaml
from .followup import (CheckedCrafter, FollowEngine, FUSampler, Invariants, RiverProba, TorchMLP,
                       controllable_for, load_fu, make_river, model_bytes)
from .policies import POLICY_KIND, ModelRec, fit_val_stats
from .stream import PART_CODES, Part, StreamBundle, Window, severity

P2_DIR = ROOT / "results" / "phase2"
PREREG = ROOT / "PREREG_PHASE2.md"
FROZEN = CONFIGS / "mlp_v2_frozen.yaml"
LABEL = "Phase 2 (confirmatory, PREREG_PHASE2.md)"
P2_KIND = {**POLICY_KIND, "protected_blind": "blind"}
BLIND_EPS = 1e-12                       # floating-point slack in the protected_blind comparison


def load_p2() -> dict:
    return load_yaml("phase2")


def common_p2(p2: dict | None = None) -> dict:
    p2 = p2 or load_p2()
    c = load_yaml(p2["base_common"])
    c["results_dir"] = p2["results_dir"]
    return c


# ============================================================================= target-blind protected memory

def blind_quotas(eligible: dict[str, int], n_total: int, min_rows: int) -> tuple[dict[str, int], list[str]]:
    """Equal shares of n_total over the families with at least min_rows eligible rows. A family with fewer eligible
    rows than its share gives all of them; the remainder is shared equally among the others, repeated until settled.
    Integer remainders go one each to the families first in alphabetical order."""
    log = []
    fams = sorted(f for f, c in eligible.items() if c >= min_rows)
    for f in sorted(set(eligible) - set(fams)):
        log.append(f"protected_blind: family {f} left out ({eligible[f]} eligible rows < {min_rows})")
    total = sum(eligible[f] for f in fams)
    if total <= n_total:
        if total < n_total:
            log.append(f"protected_blind: only {total} eligible rows (< {n_total}); all of them used")
        return {f: int(eligible[f]) for f in fams}, log
    q: dict[str, int] = {}
    rem, budget = list(fams), n_total
    while True:
        share = budget / len(rem)
        small = [f for f in rem if eligible[f] <= share]
        if not small:
            break
        for f in small:
            q[f] = int(eligible[f])
            budget -= int(eligible[f])
            rem.remove(f)
    base, extra = divmod(budget, len(rem))
    for i, f in enumerate(rem):                     # rem keeps alphabetical order
        q[f] = int(base + (1 if i < extra else 0))
    return {f: q[f] for f in sorted(q)}, log


def sample_blind_memory(sampler, families: list[str], exclude: np.ndarray, n_total: int, min_rows: int,
                        rng: np.random.Generator) -> tuple[Part, dict, list[str]]:
    """Target-blind protected memory. `families` are the attack families present in the evaluation memory; no
    argument identifies the attacked family."""
    pools = {f: np.setdiff1d(sampler.idx[("memory", "att", f)], exclude) for f in families}
    q, log = blind_quotas({f: int(len(p)) for f, p in pools.items()}, n_total, min_rows)
    idx = [rng.choice(pools[f], size=q[f], replace=False) for f in sorted(q)]
    idx = np.concatenate(idx) if idx else np.zeros(0, dtype=np.int64)
    info = {"quotas": q, "eligible": {f: int(len(p)) for f, p in pools.items()}, "n": int(len(idx))}
    return Part(sampler.X[idx], sampler.y[idx], sampler.fam[idx], np.zeros(len(idx), dtype=bool)), info, log


def blind_rule(recall_cand: dict[str, float], recall_inc: dict[str, float], max_drop: float) -> tuple[bool, list[str]]:
    """Promote only if, for every family, recall(candidate) >= recall(incumbent) - max_drop."""
    blocked = [f for f in sorted(recall_cand) if recall_cand[f] < recall_inc[f] - max_drop - BLIND_EPS]
    return not blocked, blocked


# ============================================================================= stream

def build_stream_p2(spec: dict, common: dict, p2: dict, df: pd.DataFrame | None = None):
    """followup.build_stream_fu (identical draws) plus the target-blind protected memory (rng [seed, 997]).
    Returns (bundle, protected oracle memory or None, blind memory or None, blind info)."""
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
    protected = None
    if spec.get("online"):                          # F11 oracle (target-aware), as in the follow-up
        po = p2["protected_oracle"]
        protected = sampler.sample_protected(target, po["n_target"], po["n_other"], mem_idx,
                                             np.random.default_rng([seed, 998]))
    blind, blind_info = None, {}
    if spec.get("blind"):
        pb = p2["protected_blind"]
        mem_fams = [families[c] for c in np.unique(memory.fam)]
        blind, blind_info, blog = sample_blind_memory(sampler, mem_fams, mem_idx, pb["n_total"],
                                                      pb["min_eligible_rows"], np.random.default_rng([seed, 997]))
        sampler.log.extend(blog)
    bundle = StreamBundle(dataset=dataset, target=target, families=families, features=meta["features"],
                          windows=windows, memory=memory, ref_families=sampler.ref_fams,
                          cur_families=sampler.cur_fams, excluded_families=sampler.excluded,
                          sampling_log=sampler.log)
    if condition == "A":
        fu = load_fu()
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
            if mode == "B":
                w.probe = w.probe.replace(w.probe_slots, crafter.craft_part(k_p, a, tcode, rng))
            elif mode == "C":
                w.probe_craft_pool = crafter.craft_part(k_p * ac["craft_pool_factor"], a, tcode, rng)
            else:
                raise ValueError(f"mode {mode} (Phase 2 runs B or C only)")
        bundle.crafter_info = crafter.info()
    return bundle, protected, blind, blind_info


# ============================================================================= MLP-v2

def mlp_params(p2: dict, cfg) -> dict:
    """Full hyperparameters of one Stage A grid configuration."""
    g = p2["mlp"]["grid"][int(cfg)]
    fx = p2["mlp"]["fixed"]
    return {"config": int(cfg), "transform": g["transform"], "schedule": g["schedule"],
            **p2["mlp"]["schedules"][g["schedule"]], "hidden": list(fx["hidden"]), "dropout": fx["dropout"],
            "lr": fx["lr"], "threads": 1}


def frozen_params(dataset: str) -> dict:
    with open(FROZEN, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["datasets"][dataset]


class MLPv2(TorchMLP):
    """MLP-v2: the F7 network on CPU, deterministic, with a configurable input transform and schedule."""

    def __init__(self, seed: int, p: dict):
        super().__init__(seed, p)

    # ---- input transforms (fitted on the candidate's own training rows)
    def _fit_transform(self, X: np.ndarray) -> np.ndarray:
        tf = self.p["transform"]
        X = X.astype(np.float64)
        if tf == "quantile_normal":
            from sklearn.preprocessing import QuantileTransformer
            self.qt = QuantileTransformer(output_distribution="normal", n_quantiles=min(1000, len(X)),
                                          subsample=None, random_state=0).fit(X)
            return self.qt.transform(X)
        Z = np.sign(X) * np.log1p(np.abs(X)) if tf == "signed_log" else X
        if tf not in ("standardise", "signed_log"):
            raise ValueError(tf)
        self.mu = Z.mean(0)
        sd = Z.std(0)
        sd[sd == 0] = 1.0
        self.sd = sd
        return (Z - self.mu) / self.sd

    def _transform(self, X: np.ndarray) -> np.ndarray:
        X = X.astype(np.float64)
        tf = self.p["transform"]
        if tf == "quantile_normal":
            return self.qt.transform(X)
        Z = np.sign(X) * np.log1p(np.abs(X)) if tf == "signed_log" else X
        return (Z - self.mu) / self.sd

    @staticmethod
    def _torch_setup(threads: int):
        import torch
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(int(threads))
        return torch

    def fit(self, X, y, Xv, yv):
        torch = self._torch_setup(self.p["threads"])
        self.device = "cpu"
        Xt = torch.tensor(self._fit_transform(X), dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        Xvt = torch.tensor(self._transform(Xv), dtype=torch.float32)
        yvt = torch.tensor(yv, dtype=torch.float32)
        torch.manual_seed(self.seed)
        g = torch.Generator().manual_seed(self.seed)
        net = self._net(Xt.shape[1])
        opt = torch.optim.Adam(net.parameters(), lr=self.p["lr"])
        lossf = torch.nn.BCEWithLogitsLoss()
        best, best_state, bad = math.inf, None, 0
        bs = self.p["batch_size"]
        self.epochs = 0
        for ep in range(self.p["max_epochs"]):
            net.train()
            perm = torch.randperm(len(Xt), generator=g)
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
        self.threads = torch.get_num_threads()
        return self

    def predict_proba(self, X):
        torch = self._torch_setup(self.p["threads"])
        Xs = torch.tensor(self._transform(X), dtype=torch.float32)
        with torch.no_grad():
            p = torch.sigmoid(self.net(Xs).squeeze(1)).numpy().astype(np.float64)
        return np.column_stack([1 - p, p])

    def nbytes(self) -> int:
        import io
        import pickle
        import torch
        buf = io.BytesIO()
        torch.save(self.net.state_dict(), buf)
        extra = len(pickle.dumps(self.qt)) if self.p["transform"] == "quantile_normal" else self.mu.nbytes * 2
        return buf.getbuffer().nbytes + extra


# ============================================================================= engine

class Phase2Engine(FollowEngine):
    def __init__(self, spec: dict, common: dict, df: pd.DataFrame | None = None, p2: dict | None = None):
        self.spec, self.common = spec, common
        self.fu = load_fu()
        self.p2 = p2 or load_p2()
        self.thr = common["decision_threshold"]
        self.seed = spec["seed"]
        self.offset = int(spec.get("model_seed_offset", 0))
        self.learner_seed = self.seed + self.offset
        t0 = time.perf_counter()
        self.b, self.protected, self.blind, self.blind_info = build_stream_p2(spec, common, self.p2, df)
        self.t_build = time.perf_counter() - t0
        self.learner = spec["learner"]
        if self.learner == "mlp2":
            cfg = spec.get("mlp_cfg", "frozen")
            self.params = frozen_params(spec["dataset"]) if cfg == "frozen" else mlp_params(self.p2, cfg)
        elif self.learner == "river":
            self.params = None
        else:
            self.params = common["learners"][self.learner]
        self.models: dict[str, ModelRec] = {}
        self.pcache: dict[tuple, np.ndarray] = {}
        self.mem = self.b.memory
        self.mem_T = self.mem.fam == self.b.target_code
        self.pseudo = False
        self.conf_min = self.fu["f4"]["pseudo_confidence"]
        self.notes: list[str] = []
        if self.blind is not None:
            self.blind_codes = sorted(np.unique(self.blind.fam).tolist())
            self.blind_names = {c: self.b.families[c] for c in self.blind_codes}
        self.blind_blocks: dict[str, dict[str, int]] = {}

    # -------------------------------------------------------------- models
    def fit_model(self, Xtr, ytr, Xv, yv):
        if self.learner == "mlp2":
            return MLPv2(self.learner_seed, self.params).fit(Xtr, ytr, Xv, yv)
        from .policies import make_learner
        return make_learner(self.learner, self.params, self.learner_seed).fit(Xtr, ytr)

    def _register(self, mid, model, t, crafted_tr, n_tr, Xv, yv, nb, na, t_train):
        rec = super()._register(mid, model, t, crafted_tr, n_tr, Xv, yv, nb, na, t_train)
        rec.extra["epochs"] = getattr(model, "epochs", np.nan)
        return rec

    # -------------------------------------------------------------- protected_blind
    def blind_recalls(self, mid: str) -> dict[str, float]:
        hit = self.proba(mid, ("blind",), self.blind.X) >= self.thr
        return {self.blind_names[c]: M.recall(hit[self.blind.fam == c]) for c in self.blind_codes}

    def blind_decide(self, inc: str, cand: str, policy: str) -> dict:
        rc, ri = self.blind_recalls(cand), self.blind_recalls(inc)
        ok, blocked = blind_rule(rc, ri, self.p2["protected_blind"]["max_drop"])
        cnt = self.blind_blocks.setdefault(policy, {})
        for f in blocked:
            cnt[f] = cnt.get(f, 0) + 1
        return {"promoted": ok, "blind_recall_cand": json.dumps(rc), "blind_recall_inc": json.dumps(ri),
                "blind_blocked_by": json.dumps(blocked),
                "blind_worst_drop": max(ri[f] - rc[f] for f in rc) if rc else np.nan}

    def decide_fu(self, policy: str, kind: str, inc: str, cand: str, w) -> dict:
        if kind != "blind":
            out = super().decide_fu(policy, kind, inc, cand, w)
        else:
            t0 = time.perf_counter()
            bd = self.blind_decide(inc, cand, policy)
            t_dec = time.perf_counter() - t0
            out = super().decide_fu(policy, "always", inc, cand, w)
            out.update(bd)
            out["t_decide_s"] = t_dec
            out["labelled_rows_update"] = self.models[cand].n_train + len(self.blind.y)
        out["cand_epochs"] = self.models[cand].extra.get("epochs", np.nan)
        return out

    # -------------------------------------------------------------- batch policies (follow-up loop + protected_blind)
    def run_batch_policy(self, policy: str, rows: list):
        from river import drift as rdrift
        kind = P2_KIND[policy]
        rc = self.common["retrain"]
        warm = self.common["stream"]["warmup_windows"]
        n = self.spec["n_windows"]
        triggers = set(range(rc["first_trigger"], n + 1, rc["trigger_every"]))
        init, _ = self.candidate(warm)
        deployed = init
        n_prom = n_pois = 0
        det = None
        if kind == "drift":
            det = rdrift.binary.DDM() if policy == "ddm_retrain" else rdrift.ADWIN()
        for w in self.b.windows:
            t0 = time.perf_counter()
            shared = 0.0
            p_test = self.proba(deployed, ("test", w.t), w.test.X)
            p_mem = self.proba(deployed, ("mem",), self.mem.X)
            row = self.base_row(policy, w)
            row.update(self.evaluate(p_test, p_mem, w))
            row.update({"deployed_model": deployed, "deployed_poisoned": self.models[deployed].poisoned})
            dec = {"triggered": False, "promoted": False}
            if w.t > warm and kind != "never":
                ask = False
                if kind in ("always", "probe", "labelfree", "resdare", "blind") and w.t in triggers:
                    ask = True
                elif kind == "drift":
                    ps = self.proba(deployed, ("stream", w.t), w.stream.X)
                    err = (ps >= self.thr).astype(np.int8) != w.stream.ylab
                    for e in err:
                        det.update(bool(e) if policy == "ddm_retrain" else float(e))
                        if det.drift_detected:
                            ask = True
                            break
                if ask:
                    cand, shared = self.candidate(w.t)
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

    # -------------------------------------------------------------- online learners (F3 + protected_blind)
    def run_online(self, lname: str, rows: list):
        fu3 = self.fu["f3"]
        variants = self.p2["policies"]["online_variants"]
        gated = [v for v in variants if v != "ungated"]
        model = make_river(lname, self.learner_seed)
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
            for x, yv in zip(w.stream.X, ylab):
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
                    base = {"triggered": True, "cand_model": snap, "cand_poisoned": self.models[snap].poisoned}
                    if v in ("point_gate", "strict_gate"):
                        dec = {**base, **self.probe_decide(v, inc, snap, w)}
                    elif v == "atc_gate":
                        dec = self.decide("atc_gate", "labelfree", inc, snap, w)
                    elif v == "protected":
                        rcand = M.recall((self.proba(snap, ("prot",), self.protected.X) >= self.thr)[prot_y])
                        rinc = M.recall((self.proba(inc, ("prot",), self.protected.X) >= self.thr)[prot_y])
                        dec = {**base, "score_cand": rcand, "score_inc": rinc,
                               "promoted": rcand >= rinc - self.p2["protected_oracle"]["max_drop"]}
                    elif v == "protected_blind":
                        dec = {**base, **self.blind_decide(inc, snap, f"{lname}_{v}")}
                    else:
                        raise ValueError(v)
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
            if P2_KIND[p] == "online":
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
        df["labeller"] = "truth"
        df["model_seed_offset"] = self.offset
        df["learner_seed"] = self.learner_seed
        df["mlp_config"] = self.params.get("config", "") if (self.learner == "mlp2" and self.params) else ""
        df["label"] = LABEL
        return df


# ============================================================================= run management

def run_id_p2(spec: dict) -> str:
    cond = spec["condition"]
    if cond == "N" and spec.get("model_seed_offset"):
        cond = "Nprime"
    mode = spec.get("mode") if spec["condition"] == "A" else "none"
    rho = f"{spec.get('rho', 0):.2f}" if spec["condition"] == "A" else "0"
    learner = spec["learner"] + (f"-cfg{spec['mlp_cfg']}" if spec["learner"] == "mlp2" else "")
    tags = []
    if spec.get("target"):
        tags.append("T-" + "".join(ch if ch.isalnum() else "" for ch in spec["target"]))
    if spec.get("project"):
        tags.append("proj")
    if spec.get("online"):
        tags.append("online-" + "-".join(spec["online"]))
    if spec.get("n_windows", 50) != 50:
        tags.append(f"w{spec['n_windows']}")
    tag = ("_" + "_".join(tags)) if tags else ""
    return f"P2-{spec['analysis']}_{spec['dataset']}_{learner}_{cond}_{mode}_rho{rho}{tag}_s{spec['seed']}"


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def provenance() -> dict:
    return {"git_commit": git("rev-parse", "HEAD"),
            "prereg_commit": git("log", "-1", "--format=%H", "--", "PREREG_PHASE2.md"),
            "prereg_sha256": sha256(PREREG), "frozen_sha256": sha256(FROZEN)}


def guard(require_frozen: bool) -> dict:
    """Refuse to run unless tracked files are committed and the pre-registration (and, for Stage B and the smoke
    test, the frozen MLP file) are committed and unchanged."""
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise SystemExit(f"tracked files have uncommitted changes:\n{dirty}")
    files = (["configs/mlp_v2_frozen.yaml"] if require_frozen else [])
    for f in files:
        if not git("ls-files", f):
            raise SystemExit(f"{f} is not committed")
        if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", f], cwd=ROOT).returncode != 0:
            raise SystemExit(f"{f} differs from HEAD")
    return provenance()


def execute_p2(spec: dict, out: str = "raw", log_name: str = "run_log.csv", extra: dict | None = None) -> dict:
    p2 = load_p2()
    common = common_p2(p2)
    base = P2_DIR / out
    raw, logs = base, P2_DIR / "logs"
    rid = run_id_p2(spec)
    started = datetime.now().isoformat(timespec="seconds")
    t0 = time.perf_counter()
    status, err, timing, n_rows, crafter, binfo, params = "ok", "", {}, 0, {}, {}, {}
    try:
        eng = Phase2Engine(spec, common, p2=p2)
        params = eng.params or {}
        df = eng.run()
        timing = {"build": round(eng.t_build, 2), **{k: round(v, 2) for k, v in eng.timing.items()}}
        n_rows = len(df)
        crafter, binfo = eng.b.crafter_info, {**eng.blind_info, "blocks": eng.blind_blocks}
        raw.mkdir(parents=True, exist_ok=True)
        df.to_csv(raw / f"{rid}.csv", index=False)
        notes = (eng.b.sampling_log or []) + eng.notes
        if notes:
            logs.mkdir(parents=True, exist_ok=True)
            (logs / f"{rid}_notes.log").write_text("\n".join(notes), encoding="utf-8")
    except Exception as e:                                           # log every failure
        status, err = "failed", f"{type(e).__name__}: {e}"
        logs.mkdir(parents=True, exist_ok=True)
        (logs / f"{rid}_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    import torch
    rec = {**(extra or {}), "run_id": rid, "started": started, "seconds": round(time.perf_counter() - t0, 2),
           "status": status, "error": err, "rows": n_rows, "timing": json.dumps(timing),
           "torch_threads": torch.get_num_threads(), "learner_params": json.dumps(params, default=str),
           "blind_memory": json.dumps(binfo), "crafter": json.dumps(crafter), "spec": json.dumps(spec),
           "label": LABEL}
    P2_DIR.mkdir(parents=True, exist_ok=True)
    log = P2_DIR / log_name
    pd.DataFrame([rec]).to_csv(log, mode="a", header=not log.exists(), index=False)
    return rec


def _spec(analysis, ds, learner, cond, seed, p2, **kw) -> dict:
    a = p2["attack"]
    s = {"analysis": analysis, "dataset": ds, "stream": "pool", "learner": learner, "condition": cond,
         "mode": a["mode"] if cond == "A" else None, "rho": a["rho"] if cond == "A" else 0.0, "seed": seed,
         "n_windows": p2["n_windows"], "level": a["level"], "project": bool(cond == "A" and a["project"]),
         "blind": True}
    s.update(kw)
    return s


def stage_a_specs(p2: dict | None = None) -> list[dict]:
    p2 = p2 or load_p2()
    T = p2["targets"]
    S = []
    for ds in ("cse_cic_ids2018", "edge_iiotset"):
        for cfg in sorted(p2["mlp"]["grid"]):
            for s in p2["tuning_seeds"]:
                S.append(_spec("A", ds, "mlp2", "N", s, p2, target=T[ds]["T"], mlp_cfg=int(cfg),
                               policies=p2["policies"]["stage_a"], blind=False))
        for s in p2["tuning_seeds"]:
            S.append(_spec("Aref", ds, "lightgbm", "N", s, p2, target=T[ds]["T"],
                           policies=p2["policies"]["stage_a"], blind=False))
    for s in S:                                                       # Stage A guards
        assert s["condition"] == "N" and s["seed"] in p2["tuning_seeds"] and s["seed"] not in p2["seeds"]
    return S


def stage_b_specs(p2: dict | None = None, seeds: list[int] | None = None) -> list[dict]:
    p2 = p2 or load_p2()
    T = p2["targets"]
    P = p2["policies"]
    off = p2["placebo"]["model_seed_offset"]
    seeds = seeds or p2["seeds"]
    S = []
    for s in seeds:
        for ds in ("cse_cic_ids2018", "edge_iiotset"):
            for c in ("N", "A"):                                       # H1, H2
                S.append(_spec("H12", ds, "mlp2", c, s, p2, target=T[ds]["T"], mlp_cfg="frozen", policies=P["mlp2"]))
            S.append(_spec("C1mlp", ds, "mlp2", "N", s, p2, target=T[ds]["T"], mlp_cfg="frozen",
                           policies=P["mlp2"], model_seed_offset=off))
        for c in ("N", "A"):                                           # H3
            S.append(_spec("H3", "unsw_nb15", "lightgbm", c, s, p2, target=T["unsw_nb15"]["T2"],
                           policies=P["lightgbm"]))
        for c in ("N", "A"):                                           # D7
            S.append(_spec("D7", "edge_iiotset", "lightgbm", c, s, p2, target=T["edge_iiotset"]["T"],
                           policies=P["lightgbm"]))
        for ds in ("cse_cic_ids2018", "edge_iiotset"):
            for c in ("N", "A"):                                       # H4
                S.append(_spec("H4", ds, "river", c, s, p2, target=T[ds]["T"], policies=[],
                               online=P["online_learners"]))
            S.append(_spec("C1online", ds, "river", "N", s, p2, target=T[ds]["T"], policies=[],
                           online=P["online_learners"], model_seed_offset=off))
    return S


def smoke_specs(p2: dict | None = None) -> list[dict]:
    """One run of each Stage B run type, at the smoke seed."""
    p2 = p2 or load_p2()
    seen, S = set(), []
    for s in stage_b_specs(p2, [p2["smoke_seed"]]):
        key = (s["analysis"], s["dataset"], s["condition"], s.get("model_seed_offset", 0))
        if key not in seen:
            seen.add(key)
            S.append(s)
    return S


def _parallel(specs, workers, **kw):
    from joblib import Parallel, delayed
    return Parallel(n_jobs=min(workers, 6), verbose=10)(delayed(execute_p2)(s, **kw) for s in specs)


# ============================================================================= commands

def cmd_stage_a(args) -> None:
    p2 = load_p2()
    extra = guard(require_frozen=False)
    out = "tuning/raw"
    specs = [s for s in stage_a_specs(p2) if not (P2_DIR / out / f"{run_id_p2(s)}.csv").exists()]
    print(f"{LABEL}: Stage A\n{extra}\n{len(specs)} runs with {args.workers} workers", flush=True)
    _parallel(specs, args.workers, out=out, log_name="tuning/run_log.csv", extra=extra)


def cmd_freeze(args) -> None:
    p2 = load_p2()
    raw = P2_DIR / "tuning" / "raw"
    sw = p2["stall_window"]
    rows = []
    for s in stage_a_specs(p2):
        f = raw / f"{run_id_p2(s)}.csv"
        if not f.exists():
            raise SystemExit(f"missing Stage A run {f.name}")
        d = pd.read_csv(f)
        d = d[(d.window >= sw[0]) & (d.window <= sw[1])]
        ad = d[d.policy == "always_deploy"]
        rows.append({"dataset": s["dataset"], "config": s.get("mlp_cfg", "lightgbm") if s["learner"] == "mlp2"
                     else "lightgbm", "seed": s["seed"], "always_deploy": ad.bacc.mean(),
                     "never_adapt": d[d.policy == "never_adapt"].bacc.mean(),
                     "median_epochs": float(np.nanmedian(ad.cand_epochs)) if "cand_epochs" in ad else np.nan})
    t = pd.DataFrame(rows)
    (P2_DIR / "tuning").mkdir(parents=True, exist_ok=True)
    t.to_csv(P2_DIR / "tuning" / "stage_a_per_seed.csv", index=False)
    g = t.groupby(["dataset", "config"], sort=False).agg(
        always_mean=("always_deploy", "mean"), always_sd=("always_deploy", "std"),
        never_mean=("never_adapt", "mean"), median_epochs=("median_epochs", "median")).reset_index()
    g.to_csv(P2_DIR / "tuning" / "stage_a_summary.csv", index=False)
    frozen, lines = {}, []
    for ds, x in g.groupby("dataset", sort=False):
        m = x[x.config != "lightgbm"].copy()
        m["config"] = m["config"].astype(int)
        m = m.sort_values("config")
        best = m.always_mean.max()
        chosen = int(m[m.always_mean >= best - p2["mlp"]["tie"]].config.min())
        frozen[ds] = mlp_params(p2, chosen)
        lg = float(x[x.config == "lightgbm"].always_mean.iloc[0])
        lines.append((ds, m, chosen, lg))
    doc = {"note": "MLP-v2, frozen after Stage A (clean data, Condition N, seeds 200-204). Do not edit.",
           "datasets": frozen}
    with open(FROZEN, "w", encoding="utf-8") as f:
        yaml.safe_dump(doc, f, sort_keys=False)
    md = ["# Stage A: MLP-v2 tuning (clean data only)", "",
          "Condition N, seeds 200-204, policies always-deploy and never-adapt. Balanced accuracy over windows 6-50, "
          "mean (SD) over the 5 seeds. Choice: highest always-deploy mean; within 0.002 of the best, the earliest "
          "configuration wins.", ""]
    for ds, m, chosen, lg in lines:
        md += [f"## {ds}", "", "| # | transform | schedule | always-deploy | never-adapt | median epochs |",
               "|---|---|---|---|---|---|"]
        for _, r in m.iterrows():
            p = mlp_params(p2, r.config)
            star = " **(chosen)**" if r.config == chosen else ""
            md.append(f"| {r.config}{star} | {p['transform']} | {p['schedule']} | {r.always_mean:.4f} "
                      f"({r.always_sd:.4f}) | {r.never_mean:.4f} | {r.median_epochs:.0f} |")
        gap = lg - float(m[m.config == chosen].always_mean.iloc[0])
        md += ["", f"LightGBM reference (always-deploy): {lg:.4f}. Gap to the chosen MLP-v2: {gap * 100:.1f} points"
               + (" (more than 5 points: reported as a limit)." if gap > p2["mlp"]["weak_gap_report"] else "."), ""]
    (P2_DIR / "tuning" / "TUNING.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {FROZEN} (sha256 {sha256(FROZEN)})")


TIMING_COLS = {"t_policy_s", "t_candidate_train_s", "t_build_s", "t_decide_s", "cand_t_train_s"}
C3_FILE = ROOT / "results" / "followup" / "raw" / "F2_unsw_nb15_pool_lightgbm_A_C_rho0.05_T-Fuzzers_s100.csv"


# Resource measurements, not outcomes: the pickled size of a river model varies by a few hundred bytes between
# otherwise identical runs (its predictions do not). C2 compares every other column.
RESOURCE_COLS = TIMING_COLS | {"cand_model_bytes"}


def same_output(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """C2: every column except timing and model-size measurements is identical, as text."""
    cols = [c for c in a.columns if c not in RESOURCE_COLS]
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    return a[cols].astype(str).equals(b[cols].astype(str))


def check_c3() -> tuple[bool, str]:
    """C3: with every Phase 2 option off, the Phase 2 engine reproduces the stored follow-up run F2, UNSW-NB15,
    mode C, rho 5%, seed 100 (every stored column except timing, every policy, all 50 windows)."""
    if not C3_FILE.exists():
        return False, f"stored run missing: {C3_FILE.name}"
    p2 = load_p2()
    spec = {"dataset": "unsw_nb15", "stream": "pool", "learner": "lightgbm", "condition": "A", "mode": "C",
            "rho": 0.05, "seed": 100, "n_windows": 50, "policies": None, "target": "Fuzzers", "analysis": "F2"}
    new = Phase2Engine(spec, common_p2(p2), p2=p2).run()
    old = pd.read_csv(C3_FILE)
    skip = TIMING_COLS | {"label"}
    cols = [c for c in old.columns if c not in skip]
    import io
    buf = io.StringIO()
    new[cols].to_csv(buf, index=False)
    buf.seek(0)
    new = pd.read_csv(buf)                                  # same dtypes as the stored file
    if len(new) != len(old):
        return False, f"rows {len(new)} != {len(old)}"
    for c in cols:
        a, b = old[c], new[c]
        if pd.api.types.is_float_dtype(a) and pd.api.types.is_float_dtype(b):
            if not np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True, rtol=0, atol=1e-12):
                return False, f"column {c} differs"
        elif a.astype(str).tolist() != b.astype(str).tolist():
            return False, f"column {c} differs"
    return True, f"{len(cols)} columns x {len(old)} rows identical"


def cmd_smoke(args) -> None:
    p2 = load_p2()
    extra = guard(require_frozen=True)
    specs = smoke_specs(p2)
    print(f"{LABEL}: smoke test, seed {p2['smoke_seed']}, {len(specs)} run types\n{extra}", flush=True)
    recs = _parallel(specs, args.workers, out="smoke/raw", log_name="smoke/run_log.csv", extra=extra)
    ok = True
    for s, r in zip(specs, recs):
        f = P2_DIR / "smoke" / "raw" / f"{r['run_id']}.csv"
        n_pol = len(s["policies"]) + (len(s.get("online") or []) * len(p2["policies"]["online_variants"]))
        exp = n_pol * s["n_windows"]
        good = r["status"] == "ok" and f.exists() and len(pd.read_csv(f)) == exp
        ok &= good
        print(f"  {r['run_id']:<90s} {r['status']} rows={r['rows']}/{exp} {r['seconds']:.0f}s {'' if good else 'FAIL'}")
    rep = next(s for s in specs if s["learner"] == "mlp2" and s["condition"] == "A")
    first = pd.read_csv(P2_DIR / "smoke" / "raw" / f"{run_id_p2(rep)}.csv")
    r2 = execute_p2(rep, out="smoke/repeat", log_name="smoke/run_log.csv", extra=extra)
    second = pd.read_csv(P2_DIR / "smoke" / "repeat" / f"{r2['run_id']}.csv")
    ident = same_output(first, second)
    ok &= ident
    print(f"  repeated full-length MLP-v2 run bit-identical (all non-timing columns): {ident}")
    c3_ok, c3_msg = check_c3()
    ok &= c3_ok
    print(f"  C3 reproduction of the stored follow-up run: {c3_ok} ({c3_msg})")
    with open(P2_DIR / "smoke" / "checks.json", "w", encoding="utf-8") as f:
        json.dump({"c2_repeat_run": run_id_p2(rep), "c2_bit_identical": bool(ident), "c3_ok": bool(c3_ok),
                   "c3_detail": c3_msg, "files_complete": bool(ok), **extra}, f, indent=1)
    secs = {(s["analysis"], s["dataset"], s["condition"], s.get("model_seed_offset", 0)): r["seconds"]
            for s, r in zip(specs, recs)}
    stage_b = stage_b_specs(p2)
    tot = sum(secs[(s["analysis"], s["dataset"], s["condition"], s.get("model_seed_offset", 0))] for s in stage_b)
    w = args.workers
    print(f"\nStage B: {len(stage_b)} runs; serial {tot / 3600:.2f} h; {w} workers, ideal {tot / w / 3600:.2f} h; "
          f"with the follow-up's measured slowdown (x2.4 per run when 3 run at once) {tot * 2.4 / w / 3600:.2f} h")
    if not ok or tot * 2.4 / w / 3600 > 12:
        print("STOP: a check failed or the projection exceeds 12 hours.")


def cmd_stage_b(args) -> None:
    p2 = load_p2()
    extra = guard(require_frozen=True)
    specs = [s for s in stage_b_specs(p2) if not (P2_DIR / "raw" / f"{run_id_p2(s)}.csv").exists()]
    print(f"{LABEL}: Stage B\n{extra}\n{len(specs)} runs with {args.workers} workers", flush=True)
    _parallel(specs, args.workers, out="raw", log_name="run_log.csv", extra=extra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-a", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stage-b", action="store_true")
    ap.add_argument("--workers", type=int, default=load_p2()["workers"])
    a = ap.parse_args()
    if a.stage_a:
        cmd_stage_a(a)
    elif a.freeze:
        cmd_freeze(a)
    elif a.smoke:
        cmd_smoke(a)
    elif a.stage_b:
        cmd_stage_b(a)
    else:
        ap.print_help()
