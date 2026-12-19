"""Phase 5: a sender-only attacker on UNSW-NB15 (PREREG_PHASE5.md).

A thin runner around the unchanged Phase 2 engine. src/phase2.py, phase3.py, phase4.py and followup.py are imported,
never edited. Inside `attacker(arm)` three names that src.phase2 uses to build Condition A are replaced and afterwards
restored: the list of controlled features, the projection (A-send adds the arithmetic rule) and the crafter (which
adds the checks C7 and C8).

  python -m src.phase5 --smoke [--workers 3]  seed 200: 8 runs + repeat (C2) + 4 reproductions (C3), projection
  python -m src.phase5 --main  [--workers 3]  the 240 confirmatory runs (seeds 170-199)
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import subprocess
import time
import traceback
from datetime import datetime

import numpy as np
import pandas as pd

from . import phase2 as _p2
from .attacks import load_attack_features
from .data import CONFIGS, ROOT, load_yaml
from .followup import CheckedCrafter, Invariants
from .phase2 import FROZEN, Phase2Engine, _spec, common_p2, git, sha256
from .phase3 import P3_DIR, as_stored, check_hashes, same_run

P5_DIR = ROOT / "results" / "phase5"
PREREG5 = ROOT / "PREREG_PHASE5.md"
ENGINE_CFG = CONFIGS / "phase2.yaml"
LABEL5 = "Phase 5 (confirmatory, PREREG_PHASE5.md)"
REGISTERED = ["configs/phase5.yaml", "configs/phase2.yaml", "configs/mlp_v2_frozen.yaml",
              "configs/attack_features.yaml"]
RULE_COLS = ("smean", "dur", "rate", "sload", "dload")


def load_p5() -> dict:
    return load_yaml("phase5")


def engine_cfg(p5: dict | None = None) -> dict:
    return load_yaml((p5 or load_p5())["engine_config"])


def common_p5(eng: dict, p5: dict) -> dict:
    c = common_p2(eng)
    c["results_dir"] = p5["results_dir"]
    return c


# ============================================================================= the arithmetic rule (section 4.2)

def apply_rule(X: np.ndarray, ix: dict[str, int]) -> np.ndarray:
    """Recompute smean, dur, rate, sload and dload from counts, bytes and packet gaps. Returns float64."""
    X = X.astype(np.float64, copy=True)

    def c(k):
        return X[:, ix[k]]

    sp, dp = np.maximum(c("spkts"), 1), c("dpkts")
    X[:, ix["spkts"]] = sp
    X[:, ix["smean"]] = np.round(c("sbytes") / sp)
    X[:, ix["dur"]] = np.maximum.reduce([c("dur"), c("sinpkt") * (sp - 1) / 1000,
                                         c("dinpkt") * np.maximum(dp - 1, 0) / 1000])
    d = c("dur")
    pos = d > 0
    D = np.where(pos, d, 1.0)
    dp1 = np.maximum(dp, 1)
    X[:, ix["rate"]] = np.where(pos, (sp + dp - 1) / D, c("rate"))
    X[:, ix["sload"]] = np.where(pos, 8 * c("sbytes") * (sp - 1) / sp / D, c("sload"))
    X[:, ix["dload"]] = np.where(pos, np.where(dp > 0, 8 * c("dbytes") * (dp - 1) / dp1 / D, 0.0), c("dload"))
    return X


def breaks_rule(X: np.ndarray, ix: dict[str, int], tol: float) -> dict[str, np.ndarray]:
    """Per relation: rows whose value the rule would change by more than `tol` (relative)."""
    X = X.astype(np.float64)
    R = apply_rule(X, ix)
    out = {}
    for k in RULE_COLS:
        a, b = X[:, ix[k]], R[:, ix[k]]
        out[k] = np.abs(a - b) > tol * np.maximum(np.abs(a), np.abs(b)) + 1e-3
    out["any"] = np.any(np.column_stack([out[k] for k in RULE_COLS]), axis=1)
    return out


class RuleInvariants(Invariants):
    """The registered projection, then the arithmetic rule. Recomputed values are not clipped to the observed range."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        for k in RULE_COLS:
            self.derived[self.f[k]] = True

    def project(self, X, onehot_scores=None):
        return apply_rule(super().project(X, onehot_scores), self.f).astype(np.float32)


# ============================================================================= the attacker of each condition

def features_of(p5: dict, arm: str) -> list[str]:
    which = p5["arms"][arm].get("features")
    if which is None:
        return []
    return list(p5["sender_features"]) if which == "sender" else load_attack_features("unsw_nb15")


def make_crafter(p5: dict, arm: str):
    """CheckedCrafter (same random draws) that also enforces C7 (only the permitted columns differ from the source
    target flow) and C8 (no A-send flow breaks the rule), and counts broken relations (D20)."""
    a = p5["arms"][arm]
    allowed = set(features_of(p5, arm)) | (set(p5["recomputed_by_rule"]) if a["rule"] else set())

    class Crafter5(CheckedCrafter):
        def __init__(self, *args, checker, **kw):
            super().__init__(*args, checker=checker, **kw)
            self.allowed = np.array([n in allowed for n in checker.f])
            for tol in p5["report_tolerances"]:
                self.stats.update({f"rule_{k}_{tol}": 0 for k in (*RULE_COLS, "any")})

        def craft(self, k, alpha, rng):
            src_rng = copy.deepcopy(rng)
            X = super().craft(k, alpha, rng)
            src = self.A[src_rng.choice(len(self.A), size=k, replace=k > len(self.A))]
            changed = (X != src).any(0)
            if (changed & ~self.allowed).any():
                bad = [n for n, i in self.checker.f.items() if changed[i] and not self.allowed[i]]
                raise AssertionError(f"C7: {arm} changed features outside its list: {bad}")
            for tol in p5["report_tolerances"]:
                for name, v in breaks_rule(X, self.checker.f, tol).items():
                    self.stats[f"rule_{name}_{tol}"] += int(v.sum())
            if a["rule"] and breaks_rule(X, self.checker.f, p5["rule_tolerance"])["any"].any():
                raise AssertionError("C8: an A-send flow breaks the arithmetic rule")
            return X

    return Crafter5


@contextlib.contextmanager
def attacker(p5: dict, arm: str):
    """Replace, in src.phase2 only and only inside this block, the controlled-feature list, the projection and the
    crafter. Condition N needs none of them."""
    names = ("controllable_for", "Invariants", "CheckedCrafter")
    old = {n: getattr(_p2, n) for n in names}
    try:
        if p5["arms"][arm]["condition"] == "A":
            feats = features_of(p5, arm)
            _p2.controllable_for = lambda spec: feats
            _p2.Invariants = RuleInvariants if p5["arms"][arm]["rule"] else Invariants
            _p2.CheckedCrafter = make_crafter(p5, arm)
        yield
    finally:
        for n, v in old.items():
            setattr(_p2, n, v)


# ============================================================================= run list

def spec5(cell: str, arm: str, seed: int, p5: dict, eng: dict) -> dict:
    c = p5["cells"][cell]
    return _spec(cell, c["dataset"], c["learner"], p5["arms"][arm]["condition"], seed, eng, target=c["target"],
                 policies=eng["policies"][c["learner"]])


def run_id(cell: str, arm: str, seed: int) -> str:
    return f"P5-{cell}_{arm}_s{seed}"


def main_jobs(p5: dict | None = None, seeds: list[int] | None = None) -> list[tuple[str, str, int]]:
    p5 = p5 or load_p5()
    return [(c, a, s) for s in (seeds or p5["seeds"]) for c in p5["cells"] for a in p5["arms"]]


# ============================================================================= provenance and guards

def provenance() -> dict:
    return {"git_commit": git("rev-parse", "HEAD"),
            "prereg_commit": git("log", "-1", "--format=%H", "--", "PREREG_PHASE5.md"),
            "prereg_sha256": sha256(PREREG5), "config_sha256": sha256(CONFIGS / "phase5.yaml"),
            "engine_config_sha256": sha256(ENGINE_CFG), "frozen_sha256": sha256(FROZEN)}


def guard() -> dict:
    """Refuse to run unless tracked files are committed, the registered files are committed and unchanged, the engine
    hashes match and the registered UNSW-NB15 list still has its own 16 features (C6)."""
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise SystemExit(f"tracked files have uncommitted changes:\n{dirty}")
    for f in REGISTERED:
        if not git("ls-files", f):
            raise SystemExit(f"{f} is not committed")
        if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", f], cwd=ROOT).returncode != 0:
            raise SystemExit(f"{f} differs from HEAD")
    check_hashes(load_p5())
    if (CONFIGS / "attack_features_unsw_nb15.yaml").exists() or len(load_attack_features("unsw_nb15")) != 16:
        raise SystemExit("C6: the registered UNSW-NB15 feature list has changed")
    return provenance()


# ============================================================================= running

def run_arm(cell: str, arm: str, seed: int, p5: dict, eng: dict, df=None, **over):
    spec = {**spec5(cell, arm, seed, p5, eng), **over}
    with attacker(p5, arm):
        e = Phase2Engine(spec, common_p5(eng, p5), df=df, p2=eng)
        out = e.run()
    out["label"] = LABEL5
    out["arm"] = arm
    return out, e


def execute(cell: str, arm: str, seed: int, out: str, log_name: str, extra: dict) -> dict:
    p5 = load_p5()
    eng = engine_cfg(p5)
    rid = run_id(cell, arm, seed)
    started, t0 = datetime.now().isoformat(timespec="seconds"), time.perf_counter()
    status, err, n, crafter, binfo = "ok", "", 0, {}, {}
    logs = P5_DIR / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    try:
        df, e = run_arm(cell, arm, seed, p5, eng)
        n, crafter, binfo = len(df), e.b.crafter_info, {**e.blind_info, "blocks": e.blind_blocks}
        raw = P5_DIR / out
        raw.mkdir(parents=True, exist_ok=True)
        tmp = raw / f"{rid}.tmp"
        df.to_csv(tmp, index=False)
        tmp.replace(raw / f"{rid}.csv")                    # a stopped run never leaves a partial result
        notes = (e.b.sampling_log or []) + e.notes
        if notes:
            (logs / f"{rid}_notes.log").write_text("\n".join(notes), encoding="utf-8")
    except Exception as ex:                                # log every failure
        status, err = "failed", f"{type(ex).__name__}: {ex}"
        (logs / f"{rid}_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    rec = {**extra, "run_id": rid, "cell": cell, "arm": arm, "seed": seed, "started": started,
           "seconds": round(time.perf_counter() - t0, 2), "status": status, "error": err, "rows": n,
           "blind_memory": json.dumps(binfo), "crafter": json.dumps(crafter),
           "spec": json.dumps(spec5(cell, arm, seed, p5, eng)), "label": LABEL5}
    log = P5_DIR / log_name
    log.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([rec]).to_csv(log, mode="a", header=not log.exists(), index=False)
    return rec


def reproduce(cell: str, cond: str) -> tuple[str, bool]:
    """C3: the registered list and projection through this runner equal the stored Phase 3 run."""
    p5 = load_p5()
    eng = engine_cfg(p5)
    s, T = p5["c3_seed"], p5["cells"][cell]["target"]
    tail = f"A_C_rho0.05_T-{T}_proj" if cond == "A" else f"N_none_rho0_T-{T}"
    f = P3_DIR / "raw" / f"P3-{p5['cells'][cell]['phase3']}_unsw_nb15_lightgbm_{tail}_s{s}.csv"
    new, _ = run_arm(cell, "A-both" if cond == "A" else "N", s, p5, eng)
    return f"{f.stem} ({len(new)} rows)", same_run(pd.read_csv(f), as_stored(new.drop(columns="arm")),
                                                   ["analysis", "label"])


def _parallel(calls: list, workers: int) -> list:
    from joblib import Parallel, delayed
    return Parallel(n_jobs=min(workers, 6), verbose=10)(delayed(f)(*a) for f, a in calls)


# ============================================================================= commands

def cmd_smoke(args) -> None:
    p5 = load_p5()
    extra = guard()
    s, log = p5["smoke_seed"], "smoke/run_log.csv"
    jobs = main_jobs(p5, [s])
    n_pol = len(engine_cfg(p5)["policies"]["lightgbm"])
    recs = _parallel([(execute, (c, a, sd, "smoke/raw", log, extra)) for c, a, sd in jobs], args.workers)
    rest = _parallel([(execute, ("c3", "A-send", s, "smoke/repeat", log, extra))]
                     + [(reproduce, (c, cond)) for c in p5["cells"] for cond in ("N", "A")], args.workers)
    ok = all(r["status"] == "ok" and r["rows"] == 50 * n_pol for r in recs)
    for r in recs:
        print(f"  {r['run_id']:<24s} {r['status']} rows={r['rows']} {r['seconds']:.0f}s {r['error']}")
    rid = run_id("c3", "A-send", s)
    c2 = ok and rest[0]["status"] == "ok" and same_run(pd.read_csv(P5_DIR / "smoke" / "raw" / f"{rid}.csv"),
                                                       pd.read_csv(P5_DIR / "smoke" / "repeat" / f"{rid}.csv"), [])
    c3 = all(x for _, x in rest[1:])
    hours = float(np.mean([r["seconds"] for r in recs])) * len(main_jobs(p5)) / args.workers / 3600
    rep = {"all_ok": bool(ok and c2 and c3 and hours <= p5["max_projected_hours"]), "runs_ok": bool(ok), "c2": bool(c2),
           "c3": bool(c3), "c3_detail": "; ".join(f"{m}: {'identical' if x else 'DIFFERS'}" for m, x in rest[1:]),
           "projected_hours": hours, "workers": args.workers, **extra}
    (P5_DIR / "smoke" / "checks.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))
    if not rep["all_ok"]:
        raise SystemExit("STOP: a smoke check failed.")


def cmd_main(args) -> None:
    p5 = load_p5()
    extra = guard()
    f = P5_DIR / "smoke" / "checks.json"
    chk = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if not chk.get("all_ok") or any(chk[k] != extra[k] for k in ("prereg_sha256", "config_sha256")):
        raise SystemExit("run the smoke test first, with this version of the protocol and configuration")
    jobs = [j for j in main_jobs(p5) if not (P5_DIR / "raw" / f"{run_id(*j)}.csv").exists()]
    print(f"{LABEL5}: {len(jobs)} runs with {args.workers} workers\n{extra}", flush=True)
    recs = _parallel([(execute, (*j, "raw", "run_log.csv", extra)) for j in jobs], args.workers)
    bad = [r["run_id"] for r in recs if r["status"] != "ok"]
    print(f"done: {len(recs) - len(bad)} ok, {len(bad)} failed {bad[:5]}")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--main", action="store_true")
    ap.add_argument("--workers", type=int, default=load_p5()["workers"])
    a = ap.parse_args()
    (cmd_smoke if a.smoke else cmd_main)(a)
