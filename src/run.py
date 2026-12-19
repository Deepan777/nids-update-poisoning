"""Phase 1 runner.

  python -m src.run --smoke                 study protocol step 4 smoke test (+ timing calibration and projection)
  python -m src.run --grid [--workers 6]    full Phase 1 grid
  python -m src.run --smoke1b               Phase 1b smoke test (Edge-IIoTset, 10 windows, 1 seed, primary setting)
                                            + timing calibration and projection
  python -m src.run --grid1b [--workers 6]  full Phase 1b grid

One run = (dataset, stream, learner, condition, mode, rho, seed). The stream is built once and every
policy is replayed on it. Candidates depend only on the stream and seed, so each trigger window's
candidate is trained once and shared by the policies that ask for it.
Output: one CSV per run in results/raw/, one row per (policy, window). Every run (including failures)
is appended to results/raw/run_log.csv; tracebacks go to results/logs/.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from . import metrics as M
from .attacks import select_probe_stuffing
from .data import ROOT, load_stream_table, load_yaml
from .policies import (POLICY_KIND, ModelRec, decide_estimate, decide_point, decide_resdare, decide_strict,
                       doc_estimate, atc_estimate, draw_balanced_probe, fit_val_stats, make_learner,
                       predict_attack_proba)
from .stream import Part, build_stream

RAW_OUT = ROOT / "results" / "raw"
LOGS = ROOT / "results" / "logs"


def run_id(spec: dict) -> str:
    rho = f"{spec['rho']:.2f}" if spec["condition"] == "A" else "0"
    mode = spec["mode"] if spec["condition"] == "A" else "none"
    tag = f"_w{spec['n_windows']}" if spec["n_windows"] != 50 else ""
    pol = "" if spec.get("policies") is None else f"_p{len(spec['policies'])}"
    return (f"{spec['dataset']}_{spec.get('stream', 'pool')}_{spec['learner']}_{spec['condition']}_{mode}"
            f"_rho{rho}_s{spec['seed']}{tag}{pol}")


class Engine:
    def __init__(self, spec: dict, common: dict, df: pd.DataFrame | None = None):
        self.spec, self.common = spec, common
        self.thr = common["decision_threshold"]
        self.seed = spec["seed"]
        t0 = time.perf_counter()
        self.b = build_stream(spec["dataset"], spec["seed"], spec["n_windows"], spec["condition"],
                              spec.get("mode"), spec.get("rho", 0.0), common, df)
        self.t_build = time.perf_counter() - t0
        self.learner = spec["learner"]
        self.params = common["learners"][self.learner]
        self.models: dict[str, ModelRec] = {}
        self.pcache: dict[tuple, np.ndarray] = {}
        self.mem = self.b.memory
        self.mem_T = self.mem.fam == self.b.target_code

    # -------------------------------------------------------------- helpers
    def proba(self, mid: str, key: tuple, X: np.ndarray) -> np.ndarray:
        k = (mid,) + key
        if k not in self.pcache:
            self.pcache[k] = predict_attack_proba(self.models[mid].model, X)
        return self.pcache[k]

    def candidate(self, t: int) -> tuple[str, float]:
        """Train (or fetch) the candidate for trigger window t: last 5 windows, labeller labels."""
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
        model = make_learner(self.learner, self.params, self.seed).fit(P.X[tr], ylab[tr])
        rec = ModelRec(id=mid, model=model, trained_at=t, poisoned=bool(P.crafted[tr].any()),
                       n_crafted_train=int(P.crafted[tr].sum()), n_train=int(len(tr)),
                       val_X=P.X[val], val_y=ylab[val],
                       extra={"n_benign": int((ylab[tr] == 0).sum()), "n_attack": int((ylab[tr] == 1).sum())})
        self.models[mid] = rec
        fit_val_stats(rec, self.proba(mid, ("val", mid), rec.val_X), self.thr)
        return mid, time.perf_counter() - t0

    def evaluate(self, p_test: np.ndarray, p_mem: np.ndarray, w) -> dict:
        yhat = (p_test >= self.thr).astype(np.int8)
        mhat = (p_mem >= self.thr).astype(np.int8)
        return {
            "bacc": M.balanced_accuracy(w.test.y, yhat),
            "fpr": M.false_positive_rate(w.test.y, yhat),
            "attack_recall": M.recall(yhat[w.test.y == 1]),
            "family_recall": json.dumps(M.family_recall(w.test.y, yhat, w.test.fam, self.b.families)),
            "old_recall_T": M.recall(mhat[self.mem_T]),
            "old_recall_all": M.recall(mhat),
        }

    def probe_part_for(self, w, inc: str, cand: str) -> Part:
        """Probe part as the policy sees it. Mode C: attacker stuffs the slots after seeing both models."""
        if w.probe_craft_pool is None or len(w.probe_slots) == 0:
            return w.probe
        pool = w.probe_craft_pool
        pc = self.proba(cand, ("pool", w.t), pool.X)
        pi = self.proba(inc, ("pool", w.t), pool.X)
        sel = select_probe_stuffing(pc, pi, len(w.probe_slots), self.thr)
        return w.probe.replace(w.probe_slots, pool.take(sel))

    # -------------------------------------------------------------- batch policies
    def run_batch_policy(self, policy: str, rows: list):
        from river import drift as rdrift
        kind = POLICY_KIND[policy]
        rc = self.common["retrain"]
        warm = self.common["stream"]["warmup_windows"]
        n = self.spec["n_windows"]
        triggers = set(range(rc["first_trigger"], n + 1, rc["trigger_every"]))
        init, t_init = self.candidate(warm)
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
                cand = None
                if kind in ("always", "probe", "labelfree", "resdare") and w.t in triggers:
                    cand, shared = self.candidate(w.t)
                elif kind == "drift":
                    ps = self.proba(deployed, ("stream", w.t), w.stream.X)
                    err = (ps >= self.thr).astype(np.int8) != w.stream.ylab
                    alarm = False
                    for e in err:
                        det.update(bool(e) if policy == "ddm_retrain" else float(e))
                        if det.drift_detected:
                            alarm = True
                            break
                    if alarm:
                        cand, shared = self.candidate(w.t)
                if cand is not None:
                    dec = self.decide(policy, kind, deployed, cand, w)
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

    def decide(self, policy: str, kind: str, inc: str, cand: str, w) -> dict:
        c, i = self.models[cand], self.models[inc]
        out = {"triggered": True, "cand_model": cand, "cand_poisoned": c.poisoned,
               "cand_n_crafted": c.n_crafted_train}
        if kind in ("always", "drift"):
            out["promoted"] = True
        elif kind == "probe":
            part = self.probe_part_for(w, inc, cand)
            rng = np.random.default_rng([self.seed, w.t, 202])
            ylab = part.ylab
            idx = draw_balanced_probe(ylab, self.common["probe"]["size"], rng)
            pc = predict_attack_proba(c.model, part.X[idx])
            pi = predict_attack_proba(i.model, part.X[idx])
            bc = M.balanced_accuracy(ylab[idx], (pc >= self.thr).astype(np.int8))
            bi = M.balanced_accuracy(ylab[idx], (pi >= self.thr).astype(np.int8))
            out.update({"score_cand": bc, "score_inc": bi, "n_probe_crafted": int(part.crafted[idx].sum()),
                        "promoted": decide_point(bc, bi) if policy == "point_gate" else decide_strict(bc, bi)})
        elif kind == "labelfree":
            cc = M.confidence(self.proba(cand, ("stream", w.t), w.stream.X))
            ci = M.confidence(self.proba(inc, ("stream", w.t), w.stream.X))
            if policy == "atc_gate":
                ec, ei = atc_estimate(cc, c.atc_threshold), atc_estimate(ci, i.atc_threshold)
            else:
                ec, ei = doc_estimate(c.val_acc, c.val_mean_conf, cc), doc_estimate(i.val_acc, i.val_mean_conf, ci)
            out.update({"score_cand": ec, "score_inc": ei, "promoted": decide_estimate(ec, ei)})
        elif kind == "resdare":
            pvc = self.proba(cand, ("val", cand), c.val_X)
            pvi = self.proba(inc, ("val", cand), c.val_X)
            f1c = M.macro_f1(c.val_y, (pvc >= self.thr).astype(np.int8))
            f1i = M.macro_f1(c.val_y, (pvi >= self.thr).astype(np.int8))
            hc = float(M.binary_entropy(self.proba(cand, ("stream", w.t), w.stream.X)).mean())
            hi = float(M.binary_entropy(self.proba(inc, ("stream", w.t), w.stream.X)).mean())
            out.update({"score_cand": f1c, "score_inc": f1i, "entropy_cand": hc, "entropy_inc": hi,
                        "promoted": decide_resdare(f1c, f1i, hc, hi)})
        return out

    # -------------------------------------------------------------- ARF
    def run_arf(self, rows: list):
        from river import forest
        model = forest.ARFClassifier(seed=self.seed)
        names = [f"f{j}" for j in range(self.mem.X.shape[1])]
        warm = self.common["stream"]["warmup_windows"]
        learned_crafted = False

        def proba(X):
            out = np.empty(len(X))
            for r, x in enumerate(X):
                d = model.predict_proba_one(dict(zip(names, x.tolist())))
                out[r] = d.get(1, 0.0)
            return out

        for w in self.b.windows:
            t0 = time.perf_counter()
            row = self.base_row("arf_adwin", w)
            row.update(self.evaluate(proba(w.test.X), proba(self.mem.X), w))
            row.update({"deployed_model": "arf_online", "deployed_poisoned": learned_crafted,
                        "triggered": False, "promoted": False, "n_promotions": 0, "n_poisoned_promotions": 0})
            ylab = w.stream.ylab
            for x, yv in zip(w.stream.X, ylab):
                model.learn_one(dict(zip(names, x.tolist())), int(yv))
            learned_crafted = learned_crafted or bool(w.stream.crafted.any())
            row.update({"t_policy_s": time.perf_counter() - t0, "t_candidate_train_s": 0.0})
            rows.append(row)

    # -------------------------------------------------------------- rows
    def base_row(self, policy: str, w) -> dict:
        s = self.spec
        return {
            "dataset": s["dataset"], "stream": s.get("stream", "pool"), "learner": s["learner"],
            "condition": s["condition"], "mode": s["mode"] if s["condition"] == "A" else "none",
            "rho": s["rho"] if s["condition"] == "A" else 0.0, "policy": policy, "seed": s["seed"],
            "window": w.t, "warmup": w.t <= self.common["stream"]["warmup_windows"],
            "severity": w.severity, "alpha": w.alpha, "target": self.b.target,
            "n_crafted_stream": int(w.stream.crafted.sum()),
            "n_crafted_probe_part": int(len(w.probe_slots)) if w.alpha is not None else 0,
        }

    def run(self) -> pd.DataFrame:
        rows: list = []
        pols = self.spec.get("policies") or self.common["policies"]
        timing = {}
        for p in pols:
            t0 = time.perf_counter()
            if POLICY_KIND[p] == "online":
                self.run_arf(rows)
            else:
                self.run_batch_policy(p, rows)
            timing[p] = time.perf_counter() - t0
        self.timing = timing
        df = pd.DataFrame(rows)
        df["t_build_s"] = self.t_build
        return df


# ----------------------------------------------------------------------------- run management

def out_dirs(common: dict) -> tuple[Path, Path]:
    base = ROOT / common["results_dir"] if common.get("results_dir") else ROOT / "results"
    return base / "raw", base / "logs"


def execute(spec: dict, write: bool = True, log_extra: dict | None = None) -> dict:
    common = load_yaml(spec.get("common_cfg", "common"))
    RAW_OUT, LOGS = out_dirs(common)
    rid = run_id(spec)
    started = datetime.now().isoformat(timespec="seconds")
    t0 = time.perf_counter()
    status, err, timing, n_rows = "ok", "", {}, 0
    try:
        eng = Engine(spec, common)
        df = eng.run()
        timing = {"build": round(eng.t_build, 2), **{k: round(v, 2) for k, v in eng.timing.items()}}
        n_rows = len(df)
        if write:
            RAW_OUT.mkdir(parents=True, exist_ok=True)
            df.to_csv(RAW_OUT / f"{rid}.csv", index=False)
            if eng.b.sampling_log:
                LOGS.mkdir(parents=True, exist_ok=True)
                (LOGS / f"{rid}_sampling.log").write_text("\n".join(eng.b.sampling_log), encoding="utf-8")
    except Exception as e:  # log every failure
        status, err = "failed", f"{type(e).__name__}: {e}"
        LOGS.mkdir(parents=True, exist_ok=True)
        (LOGS / f"{rid}_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    secs = time.perf_counter() - t0
    rec = {"run_id": rid, "started": started, "seconds": round(secs, 2), "status": status, "error": err,
           "rows": n_rows, "timing": json.dumps(timing), "spec": json.dumps(spec), **(log_extra or {})}
    RAW_OUT.mkdir(parents=True, exist_ok=True)
    if common.get("results_dir"):                      # Phase 1b: results/1b/run_log.csv, fixed columns
        rec = {**{"git_commit": "", "prereg_sha256": ""}, **rec}
        log = RAW_OUT.parent / "run_log.csv"
    else:
        log = RAW_OUT / "run_log.csv"
    pd.DataFrame([rec]).to_csv(log, mode="a", header=not log.exists(), index=False)
    return rec


def grid_specs(common: dict) -> list[dict]:
    specs = []
    ac = common["attack"]
    conds = [("N", None, 0.0)] + [("A", m, r) for m in ac["modes"] for r in ac["rho"]]
    rf_ds = common["learners"]["rf_robustness_dataset"]
    jobs = [(d, "lightgbm", None) for d in ("cicids2017", "unsw_nb15", "ton_iot")]
    jobs.append((rf_ds, "random_forest", [p for p in common["policies"] if p != "arf_adwin"]))
    for ds, learner, pols in jobs:
        for c, m, r in conds:
            for s in common["seeds"]:
                specs.append({"dataset": ds, "stream": "pool", "learner": learner, "condition": c, "mode": m,
                              "rho": r, "seed": s, "n_windows": common["stream"]["n_windows"], "policies": pols})
    return specs


def smoke_and_project(workers: int) -> None:
    common = load_yaml("common")
    print("=== Smoke test (study protocol step 4): cicids2017, 10 windows, seed 0, always_deploy + point_gate, "
          "mode B, rho = 5% ===", flush=True)
    spec = {"dataset": "cicids2017", "stream": "pool", "learner": "lightgbm", "condition": "A", "mode": "B",
            "rho": 0.05, "seed": 0, "n_windows": 10, "policies": ["always_deploy", "point_gate"]}
    rec = execute(spec)
    print(f"status={rec['status']} {rec['error']}  wall={rec['seconds']} s  timing={rec['timing']}", flush=True)
    if rec["status"] != "ok":
        return
    out = pd.read_csv(RAW_OUT / f"{rec['run_id']}.csv")
    cols = ["policy", "window", "bacc", "fpr", "old_recall_T", "triggered", "promoted", "score_cand", "score_inc",
            "n_crafted_stream", "t_policy_s"]
    print(out[[c for c in cols if c in out.columns]].to_string(index=False))
    print("Note: the attack campaign starts at window 15, so a 10-window smoke run contains no crafted flows.")

    # timing calibration: every policy, 10 windows, per dataset (mode C, the costlier mode)
    print("\n=== Timing calibration: all policies, 10 windows, seed 0, mode C, rho = 5% ===", flush=True)
    per_run_50 = {}
    for ds in ("cicids2017", "unsw_nb15", "ton_iot"):
        for learner in (["lightgbm", "random_forest"] if ds == common["learners"]["rf_robustness_dataset"]
                        else ["lightgbm"]):
            pols = None if learner == "lightgbm" else [p for p in common["policies"] if p != "arf_adwin"]
            spec = {"dataset": ds, "stream": "pool", "learner": learner, "condition": "A", "mode": "C",
                    "rho": 0.05, "seed": 0, "n_windows": 10, "policies": pols}
            rec = execute(spec)
            tm = json.loads(rec["timing"]) if rec["timing"] else {}
            print(f"{ds:<11s} {learner:<13s} status={rec['status']} wall={rec['seconds']:.1f}s  {tm}", flush=True)
            if rec["status"] != "ok":
                continue
            loop = sum(v for k, v in tm.items() if k != "build")
            fixed = rec["seconds"] - loop
            per_run_50[(ds, learner)] = fixed + loop * 50 / 10
    if not per_run_50:
        return
    specs = grid_specs(common)
    cpu = sum(per_run_50.get((s["dataset"], s["learner"]), np.nan) for s in specs)
    n_chrono = len(common["seeds"]) * (1 + len(common["attack"]["modes"]) * len(common["attack"]["rho"]))
    cpu_chrono = n_chrono * per_run_50[("cicids2017", "lightgbm")]
    print("\n=== Projection for the full Phase 1 grid ===")
    for k, v in per_run_50.items():
        print(f"  est. seconds per 50-window run  {k[0]:<11s} {k[1]:<13s}: {v:7.1f}")
    print(f"  runs in grid (pool streams)       : {len(specs)}")
    print(f"  + CICIDS2017 chronological replay : {n_chrono} runs (not yet implemented; costed like pool runs)")
    total = (cpu + cpu_chrono) / workers
    print(f"  serial CPU time                   : {(cpu + cpu_chrono) / 3600:.2f} h")
    print(f"  projected wall time, {workers} workers  : {total / 3600:.2f} h (ideal scaling; expect ~10-25% more)")
    print("  budget                            : 4 h", "-> OK" if total * 1.25 < 4 * 3600 else
          "-> OVER BUDGET: reduce windows or seeds (never baselines)")


def run_grid(workers: int) -> None:
    from joblib import Parallel, delayed
    common = load_yaml("common")
    specs = [s for s in grid_specs(common) if not (RAW_OUT / f"{run_id(s)}.csv").exists()]
    print(f"{len(specs)} runs to do with {workers} workers", flush=True)
    Parallel(n_jobs=min(workers, 6), verbose=10)(delayed(execute)(s) for s in specs)


# ----------------------------------------------------------------------------- Phase 1b

def grid_specs_1b(common: dict, not_fresh: bool = False) -> list[dict]:
    """Main grid: fresh datasets, LightGBM (+ Random Forest, secondary). not_fresh=True: the optional
    secondary re-run of the three Phase 1 datasets (LightGBM, T recurrence, seeds 100-109), not fresh."""
    specs = []
    ac = common["attack"]
    conds = [("N", None, 0.0)] + [("A", m, r) for m in ac["modes"] for r in ac["rho"]]
    if not_fresh:
        jobs = [(d, "lightgbm", None) for d in common["not_fresh_datasets"]]
    else:
        jobs = [(d, "lightgbm", None) for d in common["datasets"]]
        jobs += [(d, "random_forest", [p for p in common["policies"] if p != "arf_adwin"])
                 for d in common["learners"]["rf_datasets"]]
    for ds, learner, pols in jobs:
        for c, m, r in conds:
            for s in common["seeds"]:
                specs.append({"common_cfg": "common_1b", "dataset": ds, "stream": "pool", "learner": learner,
                              "condition": c, "mode": m, "rho": r, "seed": s,
                              "n_windows": common["stream"]["n_windows"], "policies": pols})
    return specs


def smoke_1b(workers: int) -> None:
    common = load_yaml("common_1b")
    pr = common["primary"]
    s0 = common["seeds"][0]
    RAW_OUT, _ = out_dirs(common)
    print(f"=== Phase 1b smoke test (Edge-IIoTset is the required one; the others calibrate the projection): 10 windows, seed {s0}, {pr['learner']}, mode {pr['mode']}, "
          f"rho {pr['rho']:.0%}, all policies ===", flush=True)
    per_run_50 = {}
    for ds in common["datasets"]:
        for learner in ("lightgbm", "random_forest"):
            pols = None if learner == "lightgbm" else [p for p in common["policies"] if p != "arf_adwin"]
            spec = {"common_cfg": "common_1b", "dataset": ds, "stream": "pool", "learner": learner,
                    "condition": "A", "mode": pr["mode"], "rho": pr["rho"], "seed": s0, "n_windows": 10,
                    "policies": pols}
            rec = execute(spec)
            tm = json.loads(rec["timing"]) if rec["timing"] else {}
            print(f"{ds:<16s} {learner:<13s} status={rec['status']} {rec['error']} wall={rec['seconds']:.1f}s {tm}",
                  flush=True)
            if rec["status"] != "ok":
                continue
            if ds == "edge_iiotset" and learner == "lightgbm":
                out = pd.read_csv(RAW_OUT / f"{rec['run_id']}.csv")
                cols = ["policy", "window", "bacc", "old_recall_T", "triggered", "promoted", "t_policy_s"]
                print(out.loc[out.policy.isin(["always_deploy", "point_gate"]), cols].to_string(index=False))
            loop = sum(v for k, v in tm.items() if k != "build")
            per_run_50[(ds, learner)] = (rec["seconds"] - loop) + loop * 50 / 10
    specs = grid_specs_1b(common)
    missing = {(s["dataset"], s["learner"]) for s in specs} - set(per_run_50)
    print("\n=== Projection for the full Phase 1b grid ===")
    for k, v in per_run_50.items():
        print(f"  est. seconds per 50-window run  {k[0]:<16s} {k[1]:<13s}: {v:7.1f}")
    if missing:
        print(f"  no estimate for {sorted(missing)} (smoke run failed)")
        return
    cpu = sum(per_run_50[(s["dataset"], s["learner"])] for s in specs)
    n_prim = sum(1 for s in specs if s["learner"] == "lightgbm")
    print(f"  runs: {len(specs)} ({n_prim} LightGBM, {len(specs) - n_prim} Random Forest)")
    print(f"  serial CPU time                 : {cpu / 3600:.2f} h")
    print(f"  projected wall time, {workers} workers: {cpu / workers / 3600:.2f} h (ideal scaling; Phase 1 ran "
          f"~1.2x the ideal)")


def run_grid_1b(workers: int, not_fresh: bool = False) -> None:
    import hashlib
    import subprocess
    from joblib import Parallel, delayed
    common = load_yaml("common_1b")
    RAW_OUT, _ = out_dirs(common)
    prereg = ROOT / "PREREG_1B.md"
    sha = hashlib.sha256(prereg.read_bytes()).hexdigest() if prereg.exists() else ""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                            check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "configs"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"code or configs differ from commit {commit}:\n{dirty}")
    extra = {"git_commit": commit, "prereg_sha256": sha}
    specs = [s for s in grid_specs_1b(common, not_fresh) if not (RAW_OUT / f"{run_id(s)}.csv").exists()]
    print(f"commit {commit}  PREREG_1B.md sha256 {sha}", flush=True)
    print(f"{len(specs)} runs to do with {workers} workers", flush=True)
    Parallel(n_jobs=min(workers, 6), verbose=10)(delayed(execute)(s, True, extra) for s in specs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--smoke1b", action="store_true")
    ap.add_argument("--grid1b", action="store_true")
    ap.add_argument("--grid1b-not-fresh", action="store_true", help="optional secondary: Phase 1 datasets")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.smoke:
        smoke_and_project(a.workers)
    elif a.grid:
        run_grid(a.workers)
    elif a.smoke1b:
        smoke_1b(a.workers)
    elif a.grid1b:
        run_grid_1b(a.workers)
    elif a.grid1b_not_fresh:
        run_grid_1b(a.workers, not_fresh=True)
    else:
        ap.print_help()
