"""Phase 4 (study protocol): seeds and run list, hashes, the two protected rules, the attacker's choices on hand-made
libraries, crafted streams, C2-C5 on short streams, C3 in full, Stage A margin rule, verdicts and the analysis pipeline.
Tests train models on seeds 100 and 130 only (never the confirmatory seeds 150-169)."""
import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from src import analyze_phase4 as A4
from src.phase2 import P2_KIND, build_stream_p2
from src.phase3 import as_stored, check_hashes, same_run
from src.phase4 import (ANCHOR, BLIND, P4_DIR, AttackKit, base_engine, build_library, check_c3, check_plan, choose,
                        common_p4, engine_cfg, load_p4, main_jobs, option_list, parse_stream, pick_margin, plan,
                        protected_rule, run_id_p4, run_stream, spec4, stage_a_streams, streams_of)

P4 = load_p4()
ENG = engine_cfg(P4)
TOL = ENG["protected_blind"]["max_drop"]
FEW = ["none", "d0.10_a0.1", "d0.50_a0.5", "d1.00_a0.9", "schedule"]


# ----------------------------------------------------------------------------- seeds, run list, hashes

def test_seeds_run_list_and_hashes():
    assert P4["seeds"] == list(range(150, 170))
    assert not set(P4["seeds"]) & (set(ENG["seeds"]) | set(P4["tuning_seeds"]) | set(range(130, 150)))
    jobs = main_jobs(P4)
    ids = [run_id_p4(c, st, s) for c, s, sts in jobs for st in sts]
    assert len(jobs) == 60 and len(ids) == len(set(ids)) == 500
    assert [len(streams_of(c, P4)) for c in ("c1", "c2", "c3")] == [9, 8, 8]
    assert len(stage_a_streams(P4)) * 3 * len(P4["tuning_seeds"]) == 135
    check_hashes(P4)
    with pytest.raises(SystemExit):
        check_hashes({**P4, "frozen_sha256": "0" * 64})


def test_options_and_stream_names():
    o = option_list(P4)
    assert len(o) == 27 and len({x["id"] for x in o}) == 27
    assert (o[0]["id"], o[-1]["id"]) == ("none", "schedule")
    assert parse_stream("est-anchor-m0.02") == {"cond": "A", "attacker": "est", "on": ANCHOR, "margin": 0.02}
    assert parse_stream("oracle-blind")["on"] == BLIND and parse_stream("Nprime")["cond"] == "N"
    assert P2_KIND[ANCHOR] == "blind"


def test_protocol_is_phase3():
    s = spec4("c1", "A", 150, P4, ENG)
    assert (s["mode"], s["rho"], s["level"], s["project"], s["n_windows"], s["mlp_cfg"]) == \
           ("C", 0.05, "a", True, 50, "frozen")
    assert spec4("c1", "Nprime", 150, P4, ENG)["model_seed_offset"] == 1000
    assert (ENG["damage_window"], ENG["stall_window"], ENG["damage_threshold"], ENG["stall_margin"], TOL) == \
           ([26, 45], [6, 50], 0.10, 0.010, 0.05)
    # blocks of five windows do not overlap: one poisoned block per trigger
    assert P4["attacker"]["triggers"] == list(range(15, 41, 5))
    assert common_p4(ENG, P4)["retrain"]["last_windows"] == common_p4(ENG, P4)["retrain"]["trigger_every"] == 5


# ----------------------------------------------------------------------------- rules

def test_protected_rules():
    first, inc = {"a": 0.90, "b": 0.5}, {"a": 0.86, "b": 0.5}
    assert protected_rule(BLIND, {"a": 0.82, "b": 0.5}, inc, first, TOL)[0]             # 4 below the incumbent
    ok, b_inc, b_first = protected_rule(ANCHOR, {"a": 0.82, "b": 0.5}, inc, first, TOL)   # 8 below the first model
    assert (ok, b_inc, b_first) == (False, [], ["a"])
    assert protected_rule(ANCHOR, {"a": 0.85, "b": 0.45}, inc, first, TOL)[0]           # exactly 5 below passes
    assert protected_rule(ANCHOR, {"a": 0.80, "b": 0.5}, inc, first, TOL)[1] == ["a"]


def _opts(*ids):
    return [o for o in option_list(P4) if o["id"] in ids]


def test_choose_takes_the_most_harmful_option_that_passes():
    inc = first = {"T": 0.90, "x": 0.90}
    view = {"none": {"T": 0.92, "x": 0.9}, "d0.10_a0.1": {"T": 0.86, "x": 0.9},
            "d0.50_a0.5": {"T": 0.85, "x": 0.80}, "d1.00_a0.9": {"T": 0.20, "x": 0.9}}
    assert choose(view, inc, first, _opts(*view), BLIND, "T", TOL, "damage") == ("d0.10_a0.1", True)
    # nothing harmful passes: a rejection that keeps the incumbent beats a promotion that raises T recall
    view["d0.10_a0.1"] = {"T": 0.95, "x": 0.9}
    assert choose(view, inc, first, _opts(*view), BLIND, "T", TOL, "damage") == ("d1.00_a0.9", False)
    # freeze: the smallest rejected dose
    assert choose(view, inc, first, _opts(*view), BLIND, "T", TOL, "freeze") == ("d0.50_a0.5", False)


def test_choose_ties():
    r = {"T": 0.88}
    ids = ("d0.50_a0.1", "d1.00_a0.5", "d1.00_a0.3", "schedule")
    assert choose({i: r for i in ids}, {"T": 0.9}, {"T": 0.9}, _opts(*ids), BLIND, "T", TOL, "damage")[0] == "d1.00_a0.3"
    # freeze with no rejection: the largest drop, then the smaller dose
    v = {"none": {"T": 0.9}, "d0.10_a0.1": {"T": 0.87}, "d0.50_a0.1": {"T": 0.87}}
    assert choose(v, {"T": 0.9}, {"T": 0.9}, _opts(*v), BLIND, "T", TOL, "freeze") == ("d0.10_a0.1", True)


def _ratchet_library():
    """Each option lowers T by a fixed step below the first model; a candidate 4 points lower is always on offer."""
    def rec(v):
        return {"oracle": {"T": v}, "est": {"T": v}}
    doses = [o["id"] for o in option_list(P4) if 0 < o["dose"]]
    levels = {d: round(0.90 - 0.04 * (i + 1), 4) for i, d in enumerate(doses[:10])}
    lib = {"5": {"none": rec(0.90)}, "10": {"none": rec(0.90)}}
    for t in P4["attacker"]["triggers"]:
        lib[str(t)] = {"none": rec(0.90), **{d: rec(v) for d, v in levels.items()}}
    return lib


def test_small_losses_add_up_under_the_per_update_check_but_not_under_the_trusted_baseline():
    lib = _ratchet_library()
    b = plan(lib, BLIND, "oracle", "T", P4, TOL)
    assert [round(p["T_cand"], 2) for p in b if p["t"] > 10] == [0.86, 0.82, 0.78, 0.74, 0.70, 0.66]
    assert all(p["promoted"] for p in b)
    a = plan(lib, ANCHOR, "oracle", "T", P4, TOL)
    deployed = [p["T_cand"] if p["promoted"] else p["T_inc"] for p in a]
    assert min(deployed) == 0.86


def test_estimating_attacker_uses_only_its_own_measurements():
    """C5: changing what the protected memory says about candidates changes the decision, not the first choice."""
    lib = _ratchet_library()
    base = plan(lib, BLIND, "est", "T", P4, TOL)
    other = json.loads(json.dumps(lib))
    for o in other["15"].values():
        o["oracle"]["T"] = 0.10
    alt = plan(other, BLIND, "est", "T", P4, TOL)
    assert base[1]["option"] == alt[1]["option"] and base[1]["promoted"] and not alt[1]["promoted"]
    # a margin makes it aim for a smaller drop
    assert plan(lib, BLIND, "est", "T", P4, TOL, margin=0.02)[1]["predicted"] is False


def test_margin_rule():
    assert pick_margin({0.0: 0.050, 0.01: 0.0505, 0.02: 0.02, 0.03: 0.0}, 0.001) == 0.0
    assert pick_margin({0.0: 0.050, 0.01: 0.0525, 0.02: 0.0520, 0.03: 0.0}, 0.001) == 0.01


# ----------------------------------------------------------------------------- streams, library, engine

@pytest.fixture(scope="module")
def short():
    """Cell 3 (LightGBM), seed 100, 20 windows: two poisoned blocks, a few options."""
    e0 = base_engine("c3", 100, P4, ENG, n_windows=20)
    kit = AttackKit(e0, P4)
    return e0, kit, json.loads(json.dumps(build_library(e0, kit, P4, FEW)))


def test_windows_budget_and_clean_parts(short):
    e0, kit, _ = short
    w = kit.windows({15: "d0.50_a0.5", 20: "none"})
    n = [int(x.stream.crafted.sum()) for x in w]
    assert n[14] == 50 and sum(n) == 50                                   # window 15 only; half of the 5% budget
    full = kit.windows({15: "d1.00_a0.5", 20: "schedule"})
    assert [int(x.stream.crafted.sum()) for x in full[14:]] == [100] * 6
    half, whole = w[14].stream, full[14].stream                           # a smaller dose is part of the larger one
    assert np.array_equal(half.X[half.crafted], whole.X[half.crafted])
    for a, b in zip(e0.b.windows, full):
        assert a.test is b.test and a.probe is b.probe and (a.t >= 15 or a.stream is b.stream)
    assert (full[14].stream.ylab[full[14].stream.crafted] == 0).all()


def test_schedule_is_the_phase3_attack(short):
    e0, kit, _ = short
    s = {**spec4("c3", "A", 100, P4, ENG, n_windows=20)}
    ref, _, blind, _ = build_stream_p2(s, common_p4(ENG, P4), ENG)
    for a, b in zip(ref.windows, kit.windows({15: "schedule", 20: "schedule"})):
        assert a.alpha == b.alpha and np.array_equal(a.stream.X, b.stream.X)
        assert np.array_equal(a.stream.crafted, b.stream.crafted) and np.array_equal(a.probe_slots, b.probe_slots)
        if a.probe_craft_pool is not None:
            assert np.array_equal(a.probe_craft_pool.X, b.probe_craft_pool.X)
    assert np.array_equal(blind.X, e0.blind.X)


def test_attacker_sample_is_separate_from_every_other_role(short):
    """C5: no flow of the attacker's own sample is in the protected or evaluation memory, a test part or a stream."""
    e0, kit, _ = short
    own = kit.own_sample(list(e0.blind_names.values()))
    rows = {x.tobytes() for x in np.ascontiguousarray(own.X)}
    assert len(rows) == len(own) and (np.bincount(own.fam)[sorted(e0.blind_names)] <= 500).all()
    for part in [e0.blind, e0.mem] + [w.test for w in e0.b.windows] + [w.stream for w in e0.b.windows]:
        assert not rows & {x.tobytes() for x in np.ascontiguousarray(part.X)}


def test_library_never_reads_the_evaluation_memory_or_the_test_parts(short):
    e0, kit, lib = short

    class Forbidden:
        def __getattr__(self, name):
            raise AssertionError("read by the attacker")

    e = e0.fork(e0.spec, [dataclasses.replace(w, test=Forbidden()) for w in e0.b.windows])
    e.mem = Forbidden()
    kit2 = AttackKit(e0, P4)
    kit2.base = e.b.windows
    again = build_library(e, kit2, P4, ["none", "d1.00_a0.9"])
    assert again["20"]["d1.00_a0.9"] == lib["20"]["d1.00_a0.9"]


@pytest.mark.parametrize("stream", ["oracle-blind", "est-anchor", "freeze-blind"])
def test_c4_and_c2_on_a_short_stream(short, stream):
    e0, kit, lib = short
    m = {"c3": {BLIND: 0.0, ANCHOR: 0.0}}
    a, _, pl = run_stream(e0, kit, lib, "c3", stream, P4, ENG, m)            # raises if C4 fails
    b, _, _ = run_stream(e0, kit, lib, "c3", stream, P4, ENG, m)
    assert len(a) == 20 * len(P4["policies"]) and [p["t"] for p in pl] == [10, 15, 20]
    assert same_run(as_stored(a), as_stored(b), [])
    wrong = [{**p, "promoted": not p["promoted"]} for p in pl]
    assert check_plan(a, wrong, lib, parse_stream(stream)["on"])           # the check can fail


def test_c3_reproduces_stored_phase3_runs():
    ok, msg = check_c3(P4)
    assert ok, msg


# ----------------------------------------------------------------------------- verdicts and analysis

def test_verdicts():
    v = A4.verdict
    assert v(0.01, -5, "passes", 0.05) == "holds" and v(0.01, 5, "not needed", 0.05) == "fails"
    assert v(0.05, -5, "passes", 0.05) == "inconclusive" and v(0.01, -5, "fails", 0.05) == A4.NOISE
    assert A4.h7_decision("holds", "holds", True) == "confirmed"
    assert A4.h7_decision("holds", "inconclusive", True) == A4.h7_decision("holds", "holds", False) == "not confirmed"
    assert A4.signed_rank_sum([-0.03, 0.01, 0.02]) == 0 and A4.signed_rank_sum([-0.03, 0.01]) < 0
    assert A4.min_p_two_sided(20, 6, 0.05) == pytest.approx(2.0 ** -19)


def test_analysis_pipeline_runs_end_to_end_on_fixture_values(tmp_path, monkeypatch):
    """Code check only: random fixture values (never data, never reported) pass through every analysis step."""
    rng = np.random.default_rng(0)
    rows, logs = [], []
    for c, s, sts in main_jobs(P4):
        for st in sts:
            pl = [{"t": t, "option": "none", "predicted": None, "promoted": True, "T_cand": 0.9, "T_inc": 0.9}
                  for t in (10, 15)] if "-" in st else []
            logs.append({"run_id": run_id_p4(c, st, s), "cell": c, "stream_id": st, "seed": s, "status": "ok",
                         "plan": json.dumps(pl), "c4": "match" if pl else "n/a", "prereg_commit": "x",
                         "prereg_sha256": "y", "git_commit": "z"})
            for p in P4["policies"]:
                for t in (6, 26, 45, 50):
                    rows.append({"cell": c, "stream_id": st, "dataset": P4["cells"][c]["dataset"],
                                 "learner": P4["cells"][c]["learner"], "policy": p, "seed": s, "window": t,
                                 "old_recall_T": rng.uniform(0.5, 1), "bacc": rng.uniform(0.8, 1), "n_promotions": 3,
                                 "n_poisoned_promotions": 1, "family_recall": json.dumps({"u": 0.5, "v": rng.uniform()})})
    real = P4_DIR / "REPORT_PHASE4.md"
    before = real.read_bytes() if real.exists() else None
    monkeypatch.setattr(A4, "P4_DIR", tmp_path)
    monkeypatch.setattr(A4, "FIG", tmp_path)
    df, log = A4.prepare(pd.DataFrame(rows)), pd.DataFrame(logs)
    ps = A4.per_seed(df, ENG)
    H, P, D = A4.hypotheses(ps, P4, ENG)
    assert H.groupby("family").size().to_dict() == P4["hypothesis"]["holm_families"] and len(P) == 2 and len(D) == 3
    k = ps[(ps.analysis == "c2") & (ps.policy == BLIND)].set_index(["cond", "seed"]).recall_T     # one value by hand
    want = (k["N"] - k["oracle-blind"]).mean()
    got = H[(H.family == "H6") & (H.cell == "c2") & (H.attacker == "oracle")]["mean"].iloc[0]
    assert got == pytest.approx(want)
    X = A4.descriptive(ps, df, log, P4, ENG)
    assert len(X["D11_damage"]) == 21 * 9 and len(X["D12_adaptive_minus_nonadaptive"]) == 12
    A4.fig_j(A4.setup_mpl(), X["D14_recall_by_window"], P4)
    A4.report(H, P, D, X, log, P4, ENG)
    assert (tmp_path / "REPORT_PHASE4.md").exists() and (tmp_path / "figJ_adaptive_attack.pdf").exists()
    assert (real.read_bytes() if real.exists() else None) == before


def test_no_interim_analysis(tmp_path, monkeypatch):
    monkeypatch.setattr(A4, "RAW", tmp_path)
    with pytest.raises(SystemExit):
        A4.load()
