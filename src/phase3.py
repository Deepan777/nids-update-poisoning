"""Phase 3: confirm the target-blind safeguard (study protocol, PREREG_PHASE3.md).

A thin runner around the unchanged Phase 2 engine (src/phase2.py, src/followup.py are imported, never edited).
Every engine setting comes from configs/phase2.yaml; configs/phase3.yaml adds only the seeds, the three H5 cells and
the registered hashes.

  python -m src.phase3 --quotas              protected_blind families and quotas per cell and seed (stream draws
                                             only, no model trained): results/phase3/prereg/blind_quotas.csv
  python -m src.phase3 --smoke [--workers 3] smoke test (seed 200): 7 run types + 1 repeat; checks C2, C3, the match
                                             with the stored Phase 2 smoke runs, and the projected runtime
  python -m src.phase3 --main [--workers 3]  the 140 confirmatory runs (seeds 130-149)
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import time
import traceback
from datetime import datetime

import pandas as pd

from .data import CONFIGS, ROOT, load_stream_table, load_yaml
from .phase2 import (FROZEN, P2_DIR, Phase2Engine, _spec, build_stream_p2, common_p2, git,
                     run_id_p2, same_output, sha256)

P3_DIR = ROOT / "results" / "phase3"
PREREG3 = ROOT / "PREREG_PHASE3.md"
ENGINE_CFG = CONFIGS / "phase2.yaml"
LABEL3 = "Phase 3 (confirmatory, PREREG_PHASE3.md)"
REGISTERED = ["configs/phase3.yaml", "configs/phase2.yaml", "configs/mlp_v2_frozen.yaml"]
P2_ANALYSIS = {("c1", False): "H12", ("c1", True): "C1mlp", ("c2", False): "H3"}   # Phase 2 names of repeated runs


def load_p3() -> dict:
    return load_yaml("phase3")


def engine_cfg(p3: dict | None = None) -> dict:
    p3 = p3 or load_p3()
    return load_yaml(p3["engine_config"])


def common_p3(eng: dict) -> dict:
    c = common_p2(eng)
    c["results_dir"] = load_p3()["results_dir"]
    return c


def check_hashes(p3: dict | None = None) -> None:
    """Refuse to run if the engine configuration or the frozen MLP-v2 file differs from the registered hash."""
    p3 = p3 or load_p3()
    for path, want in ((ENGINE_CFG, p3["engine_config_sha256"]), (FROZEN, p3["frozen_sha256"])):
        got = sha256(path)
        if got != want:
            raise SystemExit(f"{path.name}: SHA-256 {got} differs from the registered {want}")


# ============================================================================= run lists

def spec3(cell: str, cond: str, seed: int, p3: dict, eng: dict, placebo: bool = False) -> dict:
    c = p3["cells"][cell]
    kw = {"target": c["target"], "policies": eng["policies"][c["learner"]]}
    if c["learner"] == "mlp2":
        kw["mlp_cfg"] = "frozen"
    if placebo:
        kw["model_seed_offset"] = eng["placebo"]["model_seed_offset"]
    analysis = p3["placebo_analysis"] if placebo else c["analysis"]
    return _spec(analysis, c["dataset"], c["learner"], cond, seed, eng, **kw)


def run_id_p3(spec: dict) -> str:
    return "P3-" + run_id_p2(spec)[len("P2-"):]


def main_specs(p3: dict | None = None, eng: dict | None = None, seeds: list[int] | None = None) -> list[dict]:
    p3 = p3 or load_p3()
    eng = eng or engine_cfg(p3)
    S = []
    for s in (seeds or p3["seeds"]):
        for cell in ("c1", "c2", "c3"):
            for cond in ("N", "A"):
                S.append(spec3(cell, cond, s, p3, eng))
            if p3["cells"][cell]["placebo"]:
                S.append(spec3(cell, "N", s, p3, eng, placebo=True))
    return S


def smoke_specs3(p3: dict | None = None, eng: dict | None = None) -> list[dict]:
    p3 = p3 or load_p3()
    return main_specs(p3, eng, [p3["smoke_seed"]])


def cell_of(spec: dict, p3: dict) -> str:
    for k, c in p3["cells"].items():
        if c["dataset"] == spec["dataset"] and c["target"] == spec["target"] and c["learner"] == spec["learner"]:
            return k
    raise KeyError(spec)


def phase2_twin(spec: dict, p3: dict) -> dict | None:
    """The Phase 2 spec this run repeats (cells 1 and 2), or None (cell 3 is new)."""
    key = (cell_of(spec, p3), bool(spec.get("model_seed_offset")))
    return {**spec, "analysis": P2_ANALYSIS[key]} if key in P2_ANALYSIS else None


# ============================================================================= provenance and guards

def provenance() -> dict:
    return {"git_commit": git("rev-parse", "HEAD"),
            "prereg_commit": git("log", "-1", "--format=%H", "--", "PREREG_PHASE3.md"),
            "prereg_sha256": sha256(PREREG3), "frozen_sha256": sha256(FROZEN),
            "engine_config_sha256": sha256(ENGINE_CFG)}


def guard() -> dict:
    """Refuse to run unless tracked files are committed, the registered files are committed and unchanged, and the
    engine and frozen-model hashes match configs/phase3.yaml."""
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise SystemExit(f"tracked files have uncommitted changes:\n{dirty}")
    for f in REGISTERED:
        if not git("ls-files", f):
            raise SystemExit(f"{f} is not committed")
        if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", f], cwd=ROOT).returncode != 0:
            raise SystemExit(f"{f} differs from HEAD")
    check_hashes()
    return provenance()


# ============================================================================= running

def run_engine(spec: dict, eng: dict, df: pd.DataFrame | None = None):
    e = Phase2Engine(spec, common_p3(eng), df=df, p2=eng)
    out = e.run()
    out["label"] = LABEL3
    return out, e


def as_stored(df: pd.DataFrame) -> pd.DataFrame:
    """Round-trip through CSV so a fresh result has the dtypes of a stored file."""
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return pd.read_csv(buf)


def same_run(a: pd.DataFrame, b: pd.DataFrame, identity_cols) -> bool:
    """C2/C3 comparison: phase2.same_output (every column as text, except timing and model size) after dropping the
    run-identity text columns (analysis, label)."""
    drop = [c for c in identity_cols if c in a.columns]
    return same_output(a.drop(columns=drop), b.drop(columns=[c for c in drop if c in b.columns]))


def execute_p3(spec: dict, out: str = "raw", log_name: str = "run_log.csv", extra: dict | None = None) -> dict:
    eng = engine_cfg()
    rid = run_id_p3(spec)
    raw, logs = P3_DIR / out, P3_DIR / "logs"
    started = datetime.now().isoformat(timespec="seconds")
    t0 = time.perf_counter()
    status, err, timing, n_rows, crafter, binfo, params, threads = "ok", "", {}, 0, {}, {}, {}, "n/a"
    try:
        df, e = run_engine(spec, eng)
        params = e.params or {}
        timing = {"build": round(e.t_build, 2), **{k: round(v, 2) for k, v in e.timing.items()}}
        n_rows = len(df)
        crafter, binfo = e.b.crafter_info, {**e.blind_info, "blocks": e.blind_blocks}
        raw.mkdir(parents=True, exist_ok=True)
        df.to_csv(raw / f"{rid}.csv", index=False)
        notes = (e.b.sampling_log or []) + e.notes
        if notes:
            logs.mkdir(parents=True, exist_ok=True)
            (logs / f"{rid}_notes.log").write_text("\n".join(notes), encoding="utf-8")
        if spec["learner"] == "mlp2":                     # torch is used by MLP-v2 only
            import torch
            threads = torch.get_num_threads()
    except Exception as ex:                                # log every failure
        status, err = "failed", f"{type(ex).__name__}: {ex}"
        logs.mkdir(parents=True, exist_ok=True)
        (logs / f"{rid}_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    rec = {**(extra or {}), "run_id": rid, "started": started, "seconds": round(time.perf_counter() - t0, 2),
           "status": status, "error": err, "rows": n_rows, "timing": json.dumps(timing), "torch_threads": threads,
           "learner_params": json.dumps(params, default=str), "blind_memory": json.dumps(binfo),
           "crafter": json.dumps(crafter), "spec": json.dumps(spec), "label": LABEL3}
    P3_DIR.mkdir(parents=True, exist_ok=True)
    log = P3_DIR / log_name
    pd.DataFrame([rec]).to_csv(log, mode="a", header=not log.exists(), index=False)
    return rec


def _parallel(specs, workers, **kw):
    from joblib import Parallel, delayed
    return Parallel(n_jobs=min(workers, 6), verbose=10)(delayed(execute_p3)(s, **kw) for s in specs)


# ============================================================================= controls

def check_c3(p3: dict | None = None) -> tuple[bool, str]:
    """C3: the Phase 3 runner reproduces the stored Phase 2 runs listed in configs/phase3.yaml (seed 110), every
    column except timing, model size and the identity columns, every policy, all 50 windows."""
    p3 = p3 or load_p3()
    eng = engine_cfg(p3)
    p2log = pd.read_csv(P2_DIR / "run_log.csv")
    msgs, ok = [], True
    for rid in p3["c3_runs"]:
        f = P2_DIR / "raw" / f"{rid}.csv"
        row = p2log[p2log.run_id == rid]
        if not f.exists() or row.empty:
            return False, f"stored run missing: {rid}"
        stored_spec = json.loads(row.spec.iloc[0])
        cell = cell_of(stored_spec, p3)
        spec = spec3(cell, stored_spec["condition"], stored_spec["seed"], p3, eng)
        if {k: v for k, v in spec.items() if k != "analysis"} != \
                {k: v for k, v in stored_spec.items() if k != "analysis"}:
            return False, f"{rid}: Phase 3 spec differs from the stored Phase 2 spec"
        new, _ = run_engine(spec, eng)
        good = same_run(pd.read_csv(f), as_stored(new), p3["identity_cols"])
        ok &= good
        msgs.append(f"{rid}: {'identical' if good else 'DIFFERS'} ({len(new)} rows)")
    return ok, "; ".join(msgs)


def quota_table(p3: dict | None = None, seeds: list[int] | None = None) -> pd.DataFrame:
    """protected_blind families and quotas per cell and seed, from the stream draws only (no model trained)."""
    p3 = p3 or load_p3()
    eng = engine_cfg(p3)
    common = common_p3(eng)
    rows, tables = [], {}
    for cell, c in p3["cells"].items():
        tables.setdefault(c["dataset"], load_stream_table(c["dataset"]))
        for s in (seeds or p3["seeds"]):
            spec = spec3(cell, "N", s, p3, eng)
            _, _, _, info = build_stream_p2(spec, common, eng, tables[c["dataset"]])
            for fam in sorted(info["eligible"]):
                q = info["quotas"].get(fam, 0)
                rows.append({"cell": cell, "dataset": c["dataset"], "target": c["target"], "seed": s, "family": fam,
                             "eligible": info["eligible"][fam], "quota": q, "included": fam in info["quotas"]})
    return pd.DataFrame(rows)


# ============================================================================= commands

def cmd_quotas(args) -> None:
    t = quota_table()
    out = P3_DIR / "prereg"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "blind_quotas.csv", index=False)
    for (cell, ds), g in t.groupby(["cell", "dataset"]):
        inc = g[g.included]
        print(f"{cell} {ds}: families kept per seed {sorted(inc.groupby('seed').size().unique())}; "
              f"total per seed {sorted(inc.groupby('seed').quota.sum().unique())}")
    print(f"wrote {out / 'blind_quotas.csv'}")


def cmd_smoke(args) -> None:
    p3 = load_p3()
    eng = engine_cfg(p3)
    extra = guard()
    specs = smoke_specs3(p3, eng)
    print(f"{LABEL3}: smoke test, seed {p3['smoke_seed']}, {len(specs)} run types + 1 repeat\n{extra}", flush=True)
    recs = _parallel(specs, args.workers, out="smoke/raw", log_name="smoke/run_log.csv", extra=extra)
    ok, twins = True, {}
    for s, r in zip(specs, recs):
        f = P3_DIR / "smoke" / "raw" / f"{r['run_id']}.csv"
        exp = len(s["policies"]) * s["n_windows"]
        good = r["status"] == "ok" and f.exists() and len(pd.read_csv(f)) == exp
        tw = phase2_twin(s, p3)
        if good and tw is not None:
            pf = P2_DIR / "smoke" / "raw" / f"{run_id_p2(tw)}.csv"
            same = pf.exists() and same_run(pd.read_csv(pf), pd.read_csv(f), p3["identity_cols"])
            twins[r["run_id"]] = {"phase2_run": pf.name, "identical": bool(same)}
            good &= same
        ok &= good
        note = "" if tw is None else f" matches Phase 2 smoke: {twins.get(r['run_id'], {}).get('identical')}"
        print(f"  {r['run_id']:<84s} {r['status']} rows={r['rows']}/{exp} {r['seconds']:.0f}s{note}"
              f"{'' if good else ' FAIL'}")
    rep = next(s for s in specs if s["learner"] == "mlp2" and s["condition"] == "A")
    first = pd.read_csv(P3_DIR / "smoke" / "raw" / f"{run_id_p3(rep)}.csv")
    r2 = execute_p3(rep, out="smoke/repeat", log_name="smoke/run_log.csv", extra=extra)
    second = pd.read_csv(P3_DIR / "smoke" / "repeat" / f"{r2['run_id']}.csv")
    ident = same_run(first, second, [])
    ok &= ident
    print(f"  C2: repeated full-length MLP-v2 run bit-identical (all non-timing columns): {ident}")
    c3_ok, c3_msg = check_c3(p3)
    ok &= c3_ok
    print(f"  C3: reproduction of the stored Phase 2 runs: {c3_ok} ({c3_msg})")
    secs = {(s["analysis"], s["condition"]): r["seconds"] for s, r in zip(specs, recs)}
    full = main_specs(p3, eng)
    tot = sum(secs[(s["analysis"], s["condition"])] for s in full)
    w = args.workers
    proj = {"runs": len(full), "serial_h": tot / 3600, "ideal_h": tot / w / 3600, "x2.4_h": tot * 2.4 / w / 3600}
    with open(P3_DIR / "smoke" / "checks.json", "w", encoding="utf-8") as fh:
        json.dump({"c2_repeat_run": run_id_p3(rep), "c2_bit_identical": bool(ident), "c3_ok": bool(c3_ok),
                   "c3_detail": c3_msg, "phase2_smoke_match": twins, "all_ok": bool(ok), "projection": proj,
                   **extra}, fh, indent=1)
    print(f"\nMain runs: {proj['runs']}; serial {proj['serial_h']:.2f} h; {w} workers, ideal {proj['ideal_h']:.2f} h; "
          f"with the measured slowdown when 3 run at once (x2.4) {proj['x2.4_h']:.2f} h")
    if not ok:
        print("STOP: a check failed.")


def cmd_main(args) -> None:
    p3 = load_p3()
    extra = guard()
    specs = [s for s in main_specs(p3) if not (P3_DIR / "raw" / f"{run_id_p3(s)}.csv").exists()]
    print(f"{LABEL3}: main runs\n{extra}\n{len(specs)} runs with {args.workers} workers", flush=True)
    _parallel(specs, args.workers, out="raw", log_name="run_log.csv", extra=extra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quotas", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--main", action="store_true")
    ap.add_argument("--workers", type=int, default=load_p3()["workers"])
    a = ap.parse_args()
    if a.quotas:
        cmd_quotas(a)
    elif a.smoke:
        cmd_smoke(a)
    elif a.main:
        cmd_main(a)
    else:
        ap.print_help()
