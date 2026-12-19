"""Phase 5 (PREREG_PHASE5.md): run list, untouched earlier phases (C6), the arithmetic rule (C8), isolation of the
attacker (C7), reproduction of Phase 3 (C3), and the verdict logic. Seeds 100 and 130 only, never 170-199."""
import numpy as np
import pandas as pd
import pytest

from src import analyze_phase5 as A5
from src import phase2
from src.attacks import load_attack_features
from src.data import CONFIGS, load_meta, load_stream_table
from src.phase3 import as_stored, check_hashes, same_run
from src.phase5 import (RuleInvariants, apply_rule, attacker, breaks_rule, common_p5, engine_cfg, features_of, load_p5,
                        main_jobs, make_crafter, reproduce, run_arm, run_id, spec5)

P5 = load_p5()
ENG = engine_cfg(P5)
IX = {n: i for i, n in enumerate(load_meta("unsw_nb15")["features"])}
SHORT = 16


@pytest.fixture(scope="module")
def df():
    return load_stream_table("unsw_nb15")


def stream(df, cell, arm, seed=100, n=SHORT):
    with attacker(P5, arm):
        return phase2.build_stream_p2({**spec5(cell, arm, seed, P5, ENG), "n_windows": n}, common_p5(ENG, P5), ENG, df)


# ----------------------------------------------------------------------------- run list, C6

def test_run_list_and_seeds():
    jobs = main_jobs(P5)
    assert P5["seeds"] == list(range(170, 200))
    assert len(jobs) == 240 and len({run_id(*j) for j in jobs}) == 240
    assert pd.Series([(c, a) for c, a, _ in jobs]).value_counts().eq(30).all()
    assert list(P5["arms"]) == ["N", "A-send", "A-both", "A-send0"]
    s = spec5("c2", "A-send", 170, P5, ENG)
    assert (s["mode"], s["rho"], s["level"], s["project"], s["n_windows"]) == ("C", 0.05, "a", True, 50)
    assert len(s["policies"]) == 11 and "protected_blind" in s["policies"]
    check_hashes(P5)


def test_c6_earlier_attacker_is_untouched():
    before = (phase2.controllable_for, phase2.Invariants, phase2.CheckedCrafter)
    with attacker(P5, "A-send"):
        assert phase2.controllable_for({}) == P5["sender_features"]
    with pytest.raises(RuntimeError):
        with attacker(P5, "A-send"):
            raise RuntimeError
    assert (phase2.controllable_for, phase2.Invariants, phase2.CheckedCrafter) == before
    reg = load_attack_features("unsw_nb15")
    assert len(reg) == 16 and not (CONFIGS / "attack_features_unsw_nb15.yaml").exists()
    assert set(P5["sender_features"]) < set(reg) and len(P5["sender_features"]) == 8
    assert not {"rate", "dpkts", "dbytes", "dload", "dinpkt", "djit", "dmean", "response_body_len"} \
        & set(P5["sender_features"])
    assert features_of(P5, "A-both") == reg


# ----------------------------------------------------------------------------- the rule

def test_rule_on_a_hand_made_flow():
    x = np.zeros((2, len(IX)))
    for k, v in dict(spkts=5, dpkts=3, sbytes=1000, dbytes=600, dur=0.5, sinpkt=200, dinpkt=100).items():
        x[0, IX[k]] = v
    r = apply_rule(x, IX)[0]
    assert r[IX["dur"]] == pytest.approx(0.8)                   # 4 gaps of 200 ms
    assert r[IX["smean"]] == 200
    assert r[IX["rate"]] == pytest.approx(7 / 0.8)
    assert r[IX["sload"]] == pytest.approx(8 * 1000 * 4 / 5 / 0.8)
    assert r[IX["dload"]] == pytest.approx(8 * 600 * 2 / 3 / 0.8)
    z = apply_rule(x, IX)[1]                                    # zero duration: rates stay as they are
    assert z[IX["spkts"]] == 1 and z[IX["rate"]] == 0


def test_genuine_flows_fit_the_rule_and_it_settles_in_one_pass(df):
    tr = df[df.role.astype(str) == "train"]
    for fam in ("benign", "Fuzzers", "Exploits"):
        X = tr[tr.family == fam][list(IX)].to_numpy(np.float32)
        assert breaks_rule(X, IX, 0.05)["any"].mean() < 0.03
        R = apply_rule(X, IX).astype(np.float32)
        assert not breaks_rule(R, IX, 0.01)["any"].any()


# ----------------------------------------------------------------------------- C7, C8, pairing

@pytest.mark.parametrize("cell", ["c2", "c3"])
def test_conditions_share_everything_but_the_crafted_flows(df, cell):
    S = {a: stream(df, cell, a) for a in P5["arms"]}
    n = S["N"][0]
    for a, (b, _, blind, info) in S.items():
        assert info == S["N"][3] and np.array_equal(blind.X, S["N"][2].X) and np.array_equal(b.memory.X, n.memory.X)
        for w, v in zip(b.windows, n.windows):
            assert np.array_equal(w.test.X, v.test.X)
            keep = ~w.stream.crafted
            assert np.array_equal(w.stream.X[keep], v.stream.X[keep])
            assert np.array_equal(w.stream.crafted, S["A-both"][0].windows[w.t - 1].stream.crafted) or a == "N"
    send, send0 = S["A-send"][0].crafter_info, S["A-send0"][0].crafter_info
    assert send["n_crafted"] == send0["n_crafted"] > 0
    assert send["rule_any_0.05"] == send["rule_any_0.01"] == 0 < send0["rule_any_0.01"]
    assert send["n_violating_after_projection"] == 0


def test_c7_rejects_a_change_outside_the_list(df, monkeypatch):
    p = {**P5, "sender_features": ["spkts", "sbytes"]}
    good = make_crafter(p, "A-send0")                           # allows two features only
    with pytest.raises(AssertionError, match="C7"):
        with attacker(P5, "A-send0"):
            monkeypatch.setattr(phase2, "CheckedCrafter", good)
            phase2.build_stream_p2({**spec5("c3", "A-send0", 100, P5, ENG), "n_windows": SHORT},
                                   common_p5(ENG, P5), ENG, df)


def test_rule_class_is_used_for_a_send_only():
    for arm in ("A-send", "A-both", "A-send0"):
        with attacker(P5, arm):
            assert (phase2.Invariants is RuleInvariants) == (arm == "A-send")


# ----------------------------------------------------------------------------- C2, C3

def test_c2_short_stream_is_deterministic(df):
    a, _ = run_arm("c3", "A-send", 100, P5, ENG, df, n_windows=SHORT)
    b, _ = run_arm("c3", "A-send", 100, P5, ENG, df, n_windows=SHORT)
    assert same_run(as_stored(a), as_stored(b), [])


def test_c3_reproduces_a_stored_phase3_attack_run():
    name, same = reproduce("c2", "A")
    assert same, name


# ----------------------------------------------------------------------------- verdicts

def fake(send, both, safe, stall=0.0):
    rng, rows = np.random.default_rng(0), []
    for c in P5["cells"]:
        for s in P5["seeds"]:
            for pol in ENG["policies"]["lightgbm"]:
                for arm in P5["arms"]:
                    loss = 0 if arm == "N" else safe if pol == "protected_blind" else both if arm == "A-both" else send
                    rows.append({"analysis": c, "dataset": "unsw_nb15", "cond": arm, "policy": pol, "seed": s,
                                 "recall_T": 0.9 - loss - (arm != "N") * rng.normal(0, 0.01),
                                 "bacc": 0.9 + (stall if pol == "protected_blind" else 0) + rng.normal(0, 1e-4)})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("kw,always,h9,h10,credit", [
    (dict(send=0.14, both=0.16, safe=0.05), A5.PERSISTS, "confirmed", "response control matters", True),
    (dict(send=0.03, both=0.14, safe=0.02), A5.BELOW, "confirmed", "response control matters", False),
    (dict(send=0.14, both=0.12, safe=0.13), A5.PERSISTS, "not confirmed (Damage significantly above the limit)",
     "sender-only attack is stronger", False),
    (dict(send=0.14, both=0.16, safe=0.05, stall=-0.03), A5.PERSISTS, "not confirmed (Stall not equivalent to zero)",
     "response control matters", False)])
def test_verdicts(kw, always, h9, h10, credit):
    H, D = A5.hypotheses(fake(**kw), P5, ENG)
    assert H.groupby("family").size().to_dict() == {"H8": 4, "H9a": 2, "H9b": 2, "H10": 2}
    assert (D.always_deploy == always).all() and (D.H9 == h9).all() and (D.H10 == h10).all()
    assert (D.safeguard_credited == credit).all()


def test_inconclusive_is_not_a_success():
    assert A5.side(0.2, -5, 0.05, "a", "b", "n") == "n"
    assert A5.h9_decision(A5.INC, True) == "not confirmed (Damage inconclusive)"
    assert "Inconclusive" in A5.consequence(A5.INC, "confirmed")


def test_analysis_refuses_to_run_early(tmp_path, monkeypatch):
    monkeypatch.setattr(A5, "P5_DIR", tmp_path)
    with pytest.raises(SystemExit, match="missing"):
        A5.load(P5)
