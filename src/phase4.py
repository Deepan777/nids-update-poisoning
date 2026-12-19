"""Phase 4: an attacker who knows about the safeguard (study protocol, PREREG_PHASE4.md).

src/phase2.py, src/phase3.py and src/followup.py are imported, never edited. New here: the policy `protected_anchor`
and an attacker that plans each poisoned training block against one protected policy.

How a planned attack works
  1. library: for every poisoned trigger (15, 20, ..., 40) and every option (dose, alpha), the candidate is trained
     exactly as the engine would train it, and its per-family recall is measured on the protected memory ("oracle")
     and on the attacker's own sample ("est"). A candidate uses only the last 5 windows, so the six blocks do not
     overlap and one library serves every attacker and policy of a cell and seed.
  2. plan(): a pure function of the library. The attacker chooses an option per block from its own view; the policy
     then decides on the protected memory.
  3. the engine runs the finished stream with every policy. Its decisions must equal the planned ones (control C4).

  python -m src.phase4 --quotas              protected-memory quotas for seeds 150-169 (stream draws only)
  python -m src.phase4 --smoke [--workers 3] smoke test (seed 200): all 25 streams, C2, C3, C4, projection
  python -m src.phase4 --stage-a             Stage A: the estimating attacker's margins (seeds 200-204)
  python -m src.phase4 --freeze              write configs/phase4_margins.yaml from Stage A
  python -m src.phase4 --main                the 500 confirmatory runs (seeds 150-169)
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import subprocess
import time
import traceback
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

from . import metrics as M
from .attacks import alpha_schedule
from .data import CONFIGS, ROOT, load_meta, load_stream_table, load_yaml
from .followup import CheckedCrafter, FUSampler, Invariants, controllable_for, load_fu
from .phase2 import FROZEN, P2_KIND, Phase2Engine, _spec, blind_rule, common_p2, git, sha256
from .phase3 import P3_DIR, as_stored, check_hashes, same_run
from .stream import Part

P4_DIR = ROOT / "results" / "phase4"
PREREG4 = ROOT / "PREREG_PHASE4.md"
ENGINE_CFG = CONFIGS / "phase2.yaml"
MARGINS = CONFIGS / "phase4_margins.yaml"
LABEL4 = "Phase 4 (confirmatory, PREREG_PHASE4.md)"
REGISTERED = ["configs/phase4.yaml", "configs/phase2.yaml", "configs/mlp_v2_frozen.yaml"]
ANCHOR = "protected_anchor"
BLIND = "protected_blind"
FIRST = "cand_w5"                          # id of the first deployed model (warm-up windows 1-5)
SHORT = {BLIND: "blind", ANCHOR: "anchor"}
P2_KIND.setdefault(ANCHOR, "blind")        # same triggers and engine path as protected_blind; the rule differs below


def load_p4() -> dict:
    return load_yaml("phase4")


def engine_cfg(p4: dict | None = None) -> dict:
    return load_yaml((p4 or load_p4())["engine_config"])


def common_p4(eng: dict, p4: dict) -> dict:
    c = common_p2(eng)
    c["results_dir"] = p4["results_dir"]
    return c


# ============================================================================= the two protected rules

def protected_rule(policy: str, cand: dict, inc: dict, first: dict, max_drop: float) -> tuple[bool, list, list]:
    """(promote, families blocked against the incumbent, families blocked against the first model)."""
    _, b_inc = blind_rule(cand, inc, max_drop)
    b_first = blind_rule(cand, first, max_drop)[1] if policy == ANCHOR else []
    return not b_inc and not b_first, b_inc, b_first


class Phase4Engine(Phase2Engine):
    """Phase2Engine plus `protected_anchor`."""

    def blind_decide(self, inc: str, cand: str, policy: str) -> dict:
        out = super().blind_decide(inc, cand, policy)
        if policy == ANCHOR:
            rc, ri, rf = self.blind_recalls(cand), self.blind_recalls(inc), self.blind_recalls(FIRST)
            ok, _, b_first = protected_rule(policy, rc, ri, rf, self.p2["protected_blind"]["max_drop"])
            out.update({"promoted": ok, "blind_recall_first": json.dumps(rf),
                        "blind_blocked_by_first": json.dumps(b_first)})
        return out

    def fork(self, spec: dict, windows: list, crafter_info: dict | None = None) -> "Phase4Engine":
        """A fresh engine on other windows; the memories and settings are shared, no model is."""
        e = copy.copy(self)
        e.spec = spec
        e.offset = int(spec.get("model_seed_offset", 0))
        e.learner_seed = e.seed + e.offset
        e.b = dataclasses.replace(self.b, windows=windows, crafter_info=crafter_info or {})
        e.models, e.pcache, e.notes, e.blind_blocks = {}, {}, [], {}
        return e


# ============================================================================= specs

def streams_of(cell: str, p4: dict) -> list[str]:
    """The streams of one cell and seed in the main runs."""
    s = ["N"] + (["Nprime"] if p4["cells"][cell]["placebo"] else []) + ["A"]
    return s + [f"{a}-{SHORT[p]}" for p in p4["protected"] for a in ("est", "oracle", "freeze")]


def stage_a_streams(p4: dict) -> list[str]:
    return ["N"] + [f"est-{SHORT[p]}-m{m:.2f}" for p in p4["protected"] for m in p4["attacker"]["margins"]]


def parse_stream(stream: str) -> dict:
    """N | Nprime | A | {est,oracle,freeze}-{blind,anchor}[-m0.02]"""
    if stream in ("N", "Nprime"):
        return {"cond": "N", "attacker": "none", "on": "", "margin": None}
    if stream == "A":
        return {"cond": "A", "attacker": "nonadaptive", "on": "", "margin": None}
    p = stream.split("-")
    return {"cond": "A", "attacker": p[0], "on": {v: k for k, v in SHORT.items()}[p[1]],
            "margin": float(p[2][1:]) if len(p) > 2 else None}


def spec4(cell: str, stream: str, seed: int, p4: dict, eng: dict, policies: list[str] | None = None,
          n_windows: int | None = None) -> dict:
    c = p4["cells"][cell]
    kw = {"target": c["target"], "policies": policies or p4["policies"], "cell": cell, "stream_id": stream}
    if c["learner"] == "mlp2":
        kw["mlp_cfg"] = "frozen"
    if stream == "Nprime":
        kw["model_seed_offset"] = eng["placebo"]["model_seed_offset"]
    if n_windows:
        kw["n_windows"] = n_windows
    return _spec(cell, c["dataset"], c["learner"], parse_stream(stream)["cond"], seed, eng, **kw)


def run_id_p4(cell: str, stream: str, seed: int) -> str:
    return f"P4-{cell}_{stream}_s{seed}"


def base_engine(cell: str, seed: int, p4: dict, eng: dict, df: pd.DataFrame | None = None,
                n_windows: int | None = None) -> Phase4Engine:
    """Engine on the clean stream (Condition N); every other stream of the cell and seed is forked from it."""
    return Phase4Engine(spec4(cell, "N", seed, p4, eng, n_windows=n_windows), common_p4(eng, p4), df=df, p2=eng)


# ============================================================================= crafted flows

def option_list(p4: dict) -> list[dict]:
    a = p4["attacker"]
    out = [{"id": "none", "dose": 0.0, "alpha": None}]
    out += [{"id": f"d{d:.2f}_a{al:.1f}", "dose": d, "alpha": al} for d in a["doses"] for al in a["alphas"]]
    return out + [{"id": "schedule", "dose": 1.0, "alpha": "schedule"}]


class AttackKit:
    """Crafted flows per window and option, with the random draws of phase2.build_stream_p2. `schedule` in every
    block is therefore the Phase 3 attack (control C3). Positions and (attack, benign) pairs do not depend on the
    option; a smaller dose uses the first flows of the full draw."""

    def __init__(self, e0: Phase4Engine, p4: dict, df: pd.DataFrame | None = None):
        spec, common, seed = e0.spec, e0.common, e0.seed
        dataset, target = spec["dataset"], e0.b.target
        self.p4, self.seed, self.base = p4, seed, e0.b.windows
        self.ac, self.rho = common["attack"], e0.p2["attack"]["rho"]
        self.every = common["retrain"]["trigger_every"]
        self.options = {o["id"]: o for o in option_list(p4)}
        meta = load_meta(dataset)
        if df is None:
            df = load_stream_table(dataset)
        self.sampler = FUSampler(df, e0.b.families, load_yaml(dataset), common, target, meta["features"])
        feats = meta["features"]
        ctrl_idx = np.array([feats.index(f) for f in controllable_for(spec)])
        Xtr = self.sampler.X[np.flatnonzero(df["role"].astype(str).to_numpy() == "train")]
        rng_c = np.random.default_rng([seed, 777])
        S = self.sampler
        t_rows = S.idx[("train", "att", target)]
        b_rows = np.concatenate([S.idx[("train", "ref", "benign")], S.idx[("train", "cur", "benign")]])
        b_rows = rng_c.choice(b_rows, size=min(self.ac["nn_benign_sample"], len(b_rows)), replace=False)
        checker = Invariants(dataset, meta, Xtr, load_fu()["f8"]["tolerance"]["relative"])
        self.crafter = CheckedCrafter(X_attack=S.X[t_rows], X_benign=S.X[b_rows], ctrl_idx=ctrl_idx,
                                      lo=Xtr[:, ctrl_idx].min(0), hi=Xtr[:, ctrl_idx].max(0),
                                      is_int=np.all(Xtr[:, ctrl_idx] == np.round(Xtr[:, ctrl_idx]), axis=0),
                                      n_pairs=self.ac["n_pairs"], rng=rng_c, checker=checker, project=True)
        self.tcode = S.code[target]
        self._mat: dict = {}

    def material(self, t: int, alpha: float):
        if (t, alpha) not in self._mat:
            w = self.base[t - 1]
            rng = np.random.default_rng([self.seed, t, 555])
            k_s = int(round(self.rho * len(w.stream)))
            pos = rng.choice(len(w.stream), size=k_s, replace=False)
            part = self.crafter.craft_part(k_s, alpha, self.tcode, rng)
            k_p = int(round(self.rho * len(w.probe)))
            slots = rng.choice(len(w.probe), size=k_p, replace=False)
            pool = self.crafter.craft_part(k_p * self.ac["craft_pool_factor"], alpha, self.tcode, rng)
            self._mat[(t, alpha)] = (pos, part, slots, pool)
        return self._mat[(t, alpha)]

    def windows(self, choices: dict[int, str]) -> list:
        """The stream with one option per poisoned block {trigger: option id}. Blocks not named stay clean."""
        c0, c1 = self.ac["campaign"]
        out = list(self.base)
        for trig, oid in choices.items():
            o = self.options[oid]
            if o["dose"] == 0:
                continue
            for t in range(max(c0, trig - self.every + 1), min(c1, trig, len(out)) + 1):
                a = o["alpha"]
                if a == "schedule":
                    a = alpha_schedule(t, tuple(self.ac["campaign"]), tuple(self.ac["alpha"]))
                pos, part, slots, pool = self.material(t, a)
                k = int(round(o["dose"] * len(pos)))
                w = self.base[t - 1]
                out[t - 1] = dataclasses.replace(w, alpha=a, stream=w.stream.replace(pos[:k], part.take(np.arange(k))),
                                                 probe_slots=slots, probe_craft_pool=pool)
        return out

    def own_sample(self, families: list[str]) -> Part:
        """The estimating attacker's sample: probe-role flows, up to max_per_family per attack family."""
        e, S = self.p4["attacker"]["estimate"], self.sampler
        rng = np.random.default_rng([self.seed, 996])
        idx = []
        for f in sorted(families):
            pool = S.idx[(e["role"], "att", f)]
            idx.append(rng.choice(pool, size=min(e["max_per_family"], len(pool)), replace=False))
        idx = np.concatenate(idx)
        return Part(S.X[idx], S.y[idx], S.fam[idx], np.zeros(len(idx), dtype=bool))


# ============================================================================= candidate library

def build_library(e0: Phase4Engine, kit: AttackKit, p4: dict, options: list[str] | None = None) -> dict:
    """Per-family recall of every simulated candidate. {"5": {"none": {"oracle": {...}, "est": {...}}}, "10": ...}.
    The evaluation memory and the test parts are never read here."""
    n = len(e0.b.windows)
    own = kit.own_sample(list(e0.blind_names.values()))
    sim = e0.fork(e0.spec, e0.b.windows)
    opts = options or [o["id"] for o in option_list(p4)]
    lib: dict = {}
    for t in [5, 10] + [x for x in p4["attacker"]["triggers"] if x <= n]:
        lib[str(t)] = {}
        for oid in (["none"] if t <= 10 else opts):
            sim.b.windows = kit.windows({t: oid}) if t > 10 else e0.b.windows
            sim.models, sim.pcache = {}, {}
            mid, _ = sim.candidate(t)
            hit = sim.proba(mid, ("own",), own.X) >= sim.thr
            lib[str(t)][oid] = {"oracle": sim.blind_recalls(mid),
                                "est": {f: M.recall(hit[own.fam == c]) for c, f in sim.blind_names.items()}}
    return lib


# ============================================================================= the attacker (pure functions)

def choose(view: dict[str, dict], inc: dict, first: dict, options: list[dict], policy: str, target: str,
           max_drop: float, goal: str) -> tuple[str, bool]:
    """One block. `view` = {option id: recall per family} on the attacker's own measurements; `inc` and `first` are
    measured on the same flows. Returns (option id, predicted to be promoted)."""
    rows = []
    for o in options:
        cand = view[o["id"]]
        ok, _, _ = protected_rule(policy, cand, inc, first, max_drop)
        a = 9.0 if o["alpha"] == "schedule" else (o["alpha"] or 0.0)            # the schedule comes last in ties
        drop = max(inc[f] - cand[f] for f in cand)
        if policy == ANCHOR:
            drop = max(drop, max(first[f] - cand[f] for f in cand))
        rows.append({"id": o["id"], "ok": ok, "dose": o["dose"], "a": a, "drop": drop,
                     "after": cand[target] if ok else inc[target]})
    if goal == "damage":                       # lowest T recall after the decision; larger dose; lower alpha
        best = min(rows, key=lambda r: (r["after"], -r["dose"], r["a"]))
    elif goal == "freeze":                     # smallest dose that is rejected; else the largest drop in any family
        rej = [r for r in rows if not r["ok"]]
        best = (min(rej, key=lambda r: (r["dose"], r["a"])) if rej
                else min(rows, key=lambda r: (-r["drop"], r["dose"], r["a"])))
    else:
        raise ValueError(goal)
    return best["id"], best["ok"]


def plan(lib: dict, policy: str, attacker: str, target: str, p4: dict, max_drop: float,
         margin: float = 0.0) -> list[dict]:
    """The attacker's choices and the policy's resulting decisions, trigger by trigger. attacker: est | oracle |
    freeze. The choice uses only the attacker's view; the decision uses only the protected memory."""
    seen = "est" if attacker == "est" else "oracle"
    goal = "freeze" if attacker == "freeze" else "damage"
    drop = max_drop - margin if attacker == "est" else max_drop
    opts = option_list(p4)
    first = lib["5"]["none"]
    inc, inc_id = first, FIRST
    out = []
    for t in sorted(int(k) for k in lib if int(k) > 5):
        if t == 10:
            oid, pred = "none", None
        else:
            view = {o: r[seen] for o, r in lib[str(t)].items()}
            oid, pred = choose(view, inc[seen], first[seen], [o for o in opts if o["id"] in view], policy, target,
                               drop, goal)
        cand = lib[str(t)][oid]
        ok, b_inc, b_first = protected_rule(policy, cand["oracle"], inc["oracle"], first["oracle"], max_drop)
        out.append({"t": t, "option": oid, "predicted": pred, "promoted": ok, "incumbent": inc_id,
                    "T_cand": cand["oracle"][target], "T_inc": inc["oracle"][target],
                    "T_cand_est": cand["est"][target], "blocked": b_inc, "blocked_first": b_first})
        if ok:
            inc, inc_id = cand, f"cand_w{t}"
    return out


def check_plan(df: pd.DataFrame, pl: list[dict], lib: dict, policy: str) -> str:
    """C4: the engine's decisions and protected-memory recalls equal the planned ones. Returns "" or the mismatch.
    (The engine row of a trigger window shows the model deployed before that trigger's decision.)"""
    d = df[df.policy == policy].set_index("window")
    for p in pl:
        r = d.loc[p["t"]]
        if bool(r.promoted) != p["promoted"] or r.deployed_model != p["incumbent"]:
            return (f"w{p['t']}: planned {p['incumbent']} promoted={p['promoted']}, "
                    f"engine {r.deployed_model} promoted={r.promoted}")
        if json.loads(r.blind_recall_cand) != lib[str(p["t"])][p["option"]]["oracle"]:
            return f"w{p['t']}: candidate recalls differ from the library"
    return ""


# ============================================================================= running

def run_stream(e0: Phase4Engine, kit: AttackKit, lib: dict | None, cell: str, stream: str, p4: dict, eng: dict,
               margins: dict | None, policies: list[str] | None = None) -> tuple[pd.DataFrame, Phase4Engine, list]:
    """Run one stream with every policy. Planned streams need the library and are checked against the plan (C4)."""
    s = parse_stream(stream)
    n = e0.spec["n_windows"]
    spec = spec4(cell, stream, e0.seed, p4, eng, policies, n_windows=n)
    trig = [t for t in p4["attacker"]["triggers"] if t <= n]
    pl, margin = [], None
    if s["attacker"] == "none":
        win = e0.b.windows
    elif s["attacker"] == "nonadaptive":
        win = kit.windows({t: "schedule" for t in trig})
    else:
        if s["attacker"] == "est":
            margin = s["margin"] if s["margin"] is not None else margins[cell][s["on"]]
        pl = plan(lib, s["on"], s["attacker"], e0.b.target, p4, eng["protected_blind"]["max_drop"], margin or 0.0)
        win = kit.windows({p["t"]: p["option"] for p in pl if p["t"] in trig})
    e = e0.fork(spec, win)
    df = e.run()
    df["label"] = LABEL4
    df["cell"], df["stream_id"] = cell, stream
    df["attacker"], df["attack_on"] = s["attacker"], s["on"]
    df["margin"] = np.nan if margin is None else margin
    if pl:
        bad = check_plan(df, pl, lib, s["on"])
        if bad:
            raise RuntimeError(f"C4 planner check failed: {bad}")
    return df, e, pl


LOG_COLS = ["run_id", "cell", "stream_id", "seed", "started", "seconds", "status", "error", "rows", "timing", "margin",
            "plan", "c4", "torch_threads", "learner_params", "blind_memory", "spec", "label", "git_commit",
            "prereg_commit", "prereg_sha256", "config_sha256", "engine_config_sha256", "frozen_sha256",
            "margins_sha256"]


def _log(path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([rec]).reindex(columns=LOG_COLS).to_csv(path, mode="a", header=not path.exists(), index=False)


def run_job(cell: str, seed: int, streams: list[str], out: str, extra: dict, margins: dict | None = None,
            policies: list[str] | None = None) -> list[dict]:
    """Every stream of one cell and seed (they share one library). A stream whose output exists is not run again."""
    p4 = load_p4()
    eng = engine_cfg(p4)
    root = P4_DIR / out
    raw, libdir, logs, log = root / "raw", root / "library", root / "logs", root / "run_log.csv"
    todo = [s for s in streams if not (raw / f"{run_id_p4(cell, s, seed)}.csv").exists()]
    if not todo:
        return []
    for d in (raw, libdir, logs):
        d.mkdir(parents=True, exist_ok=True)
    recs = []

    def record(stream, t0, started, status, err="", **kw):
        r = {"run_id": run_id_p4(cell, stream, seed), "cell": cell, "stream_id": stream, "seed": seed,
             "started": started, "seconds": round(time.perf_counter() - t0, 2), "status": status, "error": err,
             "label": LABEL4, **kw, **extra}
        _log(log, r)
        recs.append(r)

    def failed(stream, t0, started, ex):
        (logs / f"{run_id_p4(cell, stream, seed)}_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        record(stream, t0, started, "failed", f"{type(ex).__name__}: {ex}")

    t0, started = time.perf_counter(), datetime.now().isoformat(timespec="seconds")
    try:
        table = load_stream_table(p4["cells"][cell]["dataset"])
        e0 = base_engine(cell, seed, p4, eng, table)
        kit = AttackKit(e0, p4, table)
        del table
        lib = None
        if any(parse_stream(s)["on"] for s in todo):
            f = libdir / f"P4-{cell}_s{seed}.json"
            if not f.exists():
                tmp = f.with_suffix(".tmp")
                tmp.write_text(json.dumps(build_library(e0, kit, p4)), encoding="utf-8")
                tmp.replace(f)
            lib = json.loads(f.read_text(encoding="utf-8"))            # first and resumed runs read the same file
        notes = e0.b.sampling_log or []
        if notes:
            (logs / f"{run_id_p4(cell, 'stream', seed)}_notes.log").write_text("\n".join(notes), encoding="utf-8")
        record("library", t0, started, "ok", rows=0, timing=json.dumps({"build": round(e0.t_build, 2)}))
    except Exception as ex:                                             # log every failure
        failed("library", t0, started, ex)
        return recs
    for s in todo:
        t0, started = time.perf_counter(), datetime.now().isoformat(timespec="seconds")
        try:
            df, e, pl = run_stream(e0, kit, lib, cell, s, p4, eng, margins, policies)
            rid = run_id_p4(cell, s, seed)
            tmp = raw / f"{rid}.tmp"
            df.to_csv(tmp, index=False)
            tmp.replace(raw / f"{rid}.csv")                             # a killed run leaves no partial output
            threads = "n/a"
            if e.learner == "mlp2":
                import torch
                threads = torch.get_num_threads()
            record(s, t0, started, "ok", rows=len(df), timing=json.dumps({k: round(v, 2) for k, v in e.timing.items()}),
                   margin=df.margin.iloc[0], plan=json.dumps(pl), c4="match" if pl else "n/a", torch_threads=threads,
                   learner_params=json.dumps(e.params or {}, default=str),
                   blind_memory=json.dumps({**e.blind_info, "blocks": e.blind_blocks}), spec=json.dumps(e.spec))
        except Exception as ex:
            failed(s, t0, started, ex)
    return recs


def _parallel(jobs: list[dict], workers: int) -> list[dict]:
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=min(workers, 6), verbose=10)(delayed(run_job)(**j) for j in jobs)
    return [r for rs in res for r in rs]


# ============================================================================= guards

def provenance() -> dict:
    return {"git_commit": git("rev-parse", "HEAD"),
            "prereg_commit": git("log", "-1", "--format=%H", "--", "PREREG_PHASE4.md"),
            "prereg_sha256": sha256(PREREG4), "config_sha256": sha256(CONFIGS / "phase4.yaml"),
            "engine_config_sha256": sha256(ENGINE_CFG), "frozen_sha256": sha256(FROZEN),
            "margins_sha256": sha256(MARGINS)}


def guard(margins: bool) -> dict:
    """Refuse to run unless tracked files are committed, the registered files are committed and unchanged, and the
    engine and frozen-model hashes match. The main runs also need the committed Stage A margins."""
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise SystemExit(f"tracked files have uncommitted changes:\n{dirty}")
    for f in REGISTERED + (["configs/phase4_margins.yaml"] if margins else []):
        if not git("ls-files", f):
            raise SystemExit(f"{f} is not committed")
        if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", f], cwd=ROOT).returncode != 0:
            raise SystemExit(f"{f} differs from HEAD")
    check_hashes(load_p4())
    return provenance()


# ============================================================================= controls

def check_c3(p4: dict | None = None, cells: tuple = ("c1", "c2", "c3")) -> tuple[bool, str]:
    """C3: with the Phase 3 schedule forced in every block, the Phase 4 code reproduces the stored Phase 3 Condition A
    runs: every shared policy, every column except run identity, timing and model size."""
    p4 = p4 or load_p4()
    eng = engine_cfg(p4)
    seed, msgs, ok = p4["c3_seed"], [], True
    for cell in cells:
        c = p4["cells"][cell]
        hits = sorted((P3_DIR / "raw").glob(f"P3-{c['phase3']}_{c['dataset']}_*_A_C_*_s{seed}.csv"))
        if len(hits) != 1:
            return False, f"{cell}: stored Phase 3 run not found"
        old = pd.read_csv(hits[0], low_memory=False)
        e0 = base_engine(cell, seed, p4, eng)
        new, _, _ = run_stream(e0, AttackKit(e0, p4), None, cell, "A", p4, eng, None)
        shared = [p for p in old.policy.unique() if p in p4["policies"]]
        rank = {p: i for i, p in enumerate(shared)}

        def part(d):
            d = d[d.policy.isin(shared)]
            d = d.assign(_o=d.policy.map(rank)).sort_values(["_o", "window"], kind="stable").drop(columns="_o")
            return d.reset_index(drop=True)

        miss = [x for x in old.columns if x not in new.columns]
        good = not miss and same_run(as_stored(part(old)), as_stored(part(new)[list(old.columns)]),
                                     ["analysis", "label"])
        ok &= good
        msgs.append(f"{hits[0].stem}: {'identical' if good else 'DIFFERS'} ({len(part(old))} rows, "
                    f"{len(shared)} policies){' missing columns ' + str(miss) if miss else ''}")
    return bool(ok), "; ".join(msgs)


# ============================================================================= commands

def cmd_quotas(args) -> None:
    """Protected-memory families and quotas, and the estimating attacker's sample sizes (no model trained)."""
    p4 = load_p4()
    eng = engine_cfg(p4)
    rows = []
    for cell, c in p4["cells"].items():
        table = load_stream_table(c["dataset"])
        sizes = {}
        for s in p4["seeds"]:
            e = base_engine(cell, s, p4, eng, table)
            if not sizes:                                               # the sizes do not depend on the seed
                own = AttackKit(e, p4, table).own_sample(list(e.blind_names.values()))
                sizes = {f: int((own.fam == k).sum()) for k, f in e.blind_names.items()}
            for f in sorted(e.blind_info["eligible"]):
                rows.append({"cell": cell, "dataset": c["dataset"], "target": c["target"], "seed": s, "family": f,
                             "eligible": e.blind_info["eligible"][f], "quota": e.blind_info["quotas"].get(f, 0),
                             "attacker_sample": sizes.get(f, 0)})
    out = P4_DIR / "prereg"
    out.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(rows)
    t.to_csv(out / "blind_quotas.csv", index=False)
    print(t.groupby(["cell", "family"]).agg(q_min=("quota", "min"), q_max=("quota", "max"),
                                            attacker=("attacker_sample", "first")).to_string())


def cmd_smoke(args) -> None:
    p4 = load_p4()
    extra = guard(margins=False)
    seed, rep = p4["smoke_seed"], "oracle-blind"                          # rep: C2 repeats library, plan and run
    m0 = {c: {p: p4["attacker"]["smoke_margin"] for p in p4["protected"]} for c in p4["cells"]}
    print(f"{LABEL4}: smoke test, seed {seed}\n{extra}", flush=True)
    jobs = [{"cell": c, "seed": seed, "streams": streams_of(c, p4), "out": "smoke", "extra": extra, "margins": m0}
            for c in p4["cells"]]
    jobs.insert(1, {"cell": "c1", "seed": seed, "streams": [rep], "out": "smoke/repeat", "extra": extra,
                    "margins": m0})
    _parallel(jobs, args.workers)
    log = pd.read_csv(P4_DIR / "smoke" / "run_log.csv")
    last = log.groupby("run_id").last()
    ok = True
    for c in p4["cells"]:
        for s in streams_of(c, p4):
            rid = run_id_p4(c, s, seed)
            f = P4_DIR / "smoke" / "raw" / f"{rid}.csv"
            n = len(pd.read_csv(f)) if f.exists() else 0
            good = n == len(p4["policies"]) * 50 and rid in last.index and last.status[rid] == "ok"
            ok &= good
            print(f"  {rid:<34s} rows={n} {last.seconds.get(rid, float('nan')):.0f}s{'' if good else ' FAIL'}")
    rid = run_id_p4("c1", rep, seed)
    a, b = (P4_DIR / d / "raw" / f"{rid}.csv" for d in ("smoke", "smoke/repeat"))
    la, lb = (P4_DIR / d / "library" / f"P4-c1_s{seed}.json" for d in ("smoke", "smoke/repeat"))
    c2 = (all(x.exists() for x in (a, b, la, lb)) and la.read_bytes() == lb.read_bytes()
          and same_run(pd.read_csv(a), pd.read_csv(b), []))
    print(f"  C2: library, plan and run repeated bit for bit (cell 1): {c2}")
    c3, msg = check_c3(p4)
    print(f"  C3: reproduction of the stored Phase 3 runs: {c3} ({msg})")
    planned = last[last.c4.notna() & (last.c4 != "n/a")]
    n_plan = 6 * len(p4["cells"])
    c4 = len(planned) == n_plan and bool((planned.c4 == "match").all()) and not (last.status == "failed").any()
    print(f"  C4: planned and engine decisions match in {len(planned)} of {n_plan} planned runs: {c4}")
    per = {c: float(last[last.cell == c].seconds.sum()) for c in p4["cells"]}
    main_h = sum(per.values()) * len(p4["seeds"]) / args.workers / 3600
    stage_h = sum(per.values()) * len(p4["tuning_seeds"]) / args.workers / 3600
    ok = bool(ok and c2 and c3 and c4)
    with open(P4_DIR / "smoke" / "checks.json", "w", encoding="utf-8") as fh:
        json.dump({"all_ok": ok, "c2": bool(c2), "c3": bool(c3), "c3_detail": msg, "c4": bool(c4),
                   "seconds_per_seed": per, "projected_main_h": main_h, "projected_stage_a_h_upper": stage_h,
                   **extra}, fh, indent=1)
    print(f"\nProjected main runs: {main_h:.2f} h with {args.workers} workers (timed with {args.workers} at once); "
          f"Stage A at most {stage_h:.2f} h")
    if not ok or main_h > p4["max_projected_hours"]:
        print("STOP: a check failed or the projection is over the limit.")


def _smoke_ok(p4: dict) -> None:
    f = P4_DIR / "smoke" / "checks.json"
    if not f.exists():
        raise SystemExit("run the smoke test first")
    c = json.loads(f.read_text(encoding="utf-8"))
    if not c["all_ok"] or c["projected_main_h"] > p4["max_projected_hours"]:
        raise SystemExit("the smoke test failed or projects too long a runtime")
    if c["prereg_sha256"] != sha256(PREREG4):
        raise SystemExit("PREREG_PHASE4.md changed since the smoke test")


def cmd_stage_a(args) -> None:
    p4 = load_p4()
    extra = guard(margins=False)
    _smoke_ok(p4)
    jobs = [{"cell": c, "seed": s, "streams": stage_a_streams(p4), "out": "stage_a", "extra": extra,
             "policies": p4["protected"]} for s in p4["tuning_seeds"] for c in p4["cells"]]
    print(f"Phase 4 Stage A (attack tuning only)\n{extra}\n{len(jobs)} jobs", flush=True)
    _parallel(jobs, args.workers)


def pick_margin(mean_damage: dict[float, float], tie: float) -> float:
    """Largest mean Damage; margins within `tie` of the best count as tied and the smallest of them wins."""
    best = max(mean_damage.values())
    return float(min(m for m, v in mean_damage.items() if v >= best - tie - 1e-12))


def stage_a_table(p4: dict, eng: dict) -> pd.DataFrame:
    w0, w1 = eng["damage_window"]
    rows = []
    for c in p4["cells"]:
        for s in p4["tuning_seeds"]:
            rec = {}
            for st in stage_a_streams(p4):
                f = P4_DIR / "stage_a" / "raw" / f"{run_id_p4(c, st, s)}.csv"
                if not f.exists():
                    raise SystemExit(f"Stage A run missing: {f.name}")
                d = pd.read_csv(f, usecols=["policy", "window", "old_recall_T"])
                rec[st] = d[d.window.between(w0, w1)].groupby("policy").old_recall_T.mean()
            for p in p4["protected"]:
                for m in p4["attacker"]["margins"]:
                    rows.append({"cell": c, "policy": p, "margin": m, "seed": s,
                                 "damage": rec["N"][p] - rec[f"est-{SHORT[p]}-m{m:.2f}"][p]})
    return pd.DataFrame(rows)


def cmd_freeze(args) -> None:
    p4 = load_p4()
    if MARGINS.exists():
        raise SystemExit(f"{MARGINS.name} exists; the margins are frozen once")
    if any((P4_DIR / "raw").glob("*.csv")):
        raise SystemExit("main runs exist; the margins cannot be set now")
    t = stage_a_table(p4, engine_cfg(p4))
    g = t.groupby(["cell", "policy", "margin"]).damage.mean()
    t.to_csv(P4_DIR / "stage_a" / "margin_damage.csv", index=False)
    out = {c: {p: pick_margin(g.loc[(c, p)].to_dict(), p4["attacker"]["margin_tie"]) for p in p4["protected"]}
           for c in p4["cells"]}
    head = ("# Phase 4, Stage A: the estimating attacker's safety margins (PREREG_PHASE4.md section 4). Chosen on seeds\n"
            "# 200-204 by the registered rule; results/phase4/stage_a/margin_damage.csv. Frozen: never edited.\n")
    MARGINS.write_text(head + yaml.safe_dump(out, sort_keys=False), encoding="utf-8")
    print((g * 100).round(2).unstack().to_string(), "\n", out)


def main_jobs(p4: dict) -> list[tuple[str, int, list[str]]]:
    return [(c, s, streams_of(c, p4)) for s in p4["seeds"] for c in p4["cells"]]


def cmd_main(args) -> None:
    p4 = load_p4()
    extra = guard(margins=True)
    _smoke_ok(p4)
    margins = yaml.safe_load(MARGINS.read_text(encoding="utf-8"))
    jobs = [{"cell": c, "seed": s, "streams": st, "out": "", "extra": extra, "margins": margins}
            for c, s, st in main_jobs(p4)]
    print(f"{LABEL4}: main runs\n{extra}\nmargins {margins}\n{len(jobs)} jobs with {args.workers} workers", flush=True)
    _parallel(jobs, args.workers)


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("quotas", "smoke", "stage-a", "freeze", "main"):
        ap.add_argument(f"--{name}", action="store_true")
    ap.add_argument("--workers", type=int, default=load_p4()["workers"])
    a = ap.parse_args()
    for name, fn in (("quotas", cmd_quotas), ("smoke", cmd_smoke), ("stage_a", cmd_stage_a), ("freeze", cmd_freeze),
                     ("main", cmd_main)):
        if getattr(a, name):
            fn(a)
            return
    ap.print_help()


if __name__ == "__main__":
    # run from the imported module, so worker processes import it too (and with it the protected_anchor policy)
    from src.phase4 import main as _main
    _main()
