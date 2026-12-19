"""Phase 3 (study protocol): seeds and run list, registered hashes, C3 (reproduction of stored Phase 2 runs), C2 on a short
stream, the target-blind memory under N, A and N', the decision rule and the statistics. Tests use seeds 100 and 110
only (never the confirmatory seeds 130-149)."""
import json

import numpy as np
import pandas as pd
import pytest

from src import analyze_phase2 as A2
from src import analyze_phase3 as A3
from src.data import load_stream_table
from src.phase2 import build_stream_p2, run_id_p2, stage_b_specs
from src.phase3 import (P3_DIR, as_stored, check_c3, check_hashes, common_p3, engine_cfg, load_p3, main_specs, phase2_twin,
                        run_engine, run_id_p3, same_run, smoke_specs3, spec3)

P3 = load_p3()
ENG = engine_cfg(P3)
SHORT = 16


# ----------------------------------------------------------------------------- seeds, run lists, hashes

def test_seeds_and_run_list():
    m = main_specs(P3, ENG)
    assert P3["seeds"] == list(range(130, 150))
    assert not set(P3["seeds"]) & (set(ENG["seeds"]) | set(ENG["tuning_seeds"]))
    assert len(m) == 140 and len({run_id_p3(s) for s in m}) == 140
    assert all(run_id_p3(s).startswith("P3-") for s in m)
    count = pd.Series([(s["analysis"], s["condition"]) for s in m]).value_counts().to_dict()
    assert count == {("H5c1", "N"): 20, ("H5c1", "A"): 20, ("C1", "N"): 20, ("H5c2", "N"): 20, ("H5c2", "A"): 20,
                     ("H5c3", "N"): 20, ("H5c3", "A"): 20}
    for a in ("H5c1", "C1", "H5c2", "H5c3"):                             # N, A and N' paired by seed
        assert sorted(s["seed"] for s in m if s["analysis"] == a and s["condition"] == "N") == P3["seeds"]
    assert all(_policies_ok(s) for s in m)
    sm = smoke_specs3(P3, ENG)
    assert len(sm) == 7 and all(s["seed"] == 200 for s in sm)


def _policies_ok(s):
    return "protected_blind" in s["policies"] and s["policies"] == ENG["policies"][s["learner"]] and s["blind"]


def test_registered_hashes_match():
    check_hashes(P3)
    with pytest.raises(SystemExit):
        check_hashes({**P3, "frozen_sha256": "0" * 64})
    with pytest.raises(SystemExit):
        check_hashes({**P3, "engine_config_sha256": "0" * 64})


def test_attack_and_protocol_are_phase2():
    for s in main_specs(P3, ENG, [130]):
        if s["condition"] == "A":
            assert (s["mode"], s["rho"], s["level"], s["project"]) == ("C", 0.05, "a", True)
        assert s["n_windows"] == 50 and s["stream"] == "pool"
    assert (ENG["damage_window"], ENG["stall_window"]) == ([26, 45], [6, 50])
    assert (ENG["damage_threshold"], ENG["stall_margin"], ENG["placebo_margin"]) == (0.10, 0.010, 0.05)
    assert ENG["protected_blind"]["max_drop"] == 0.05 and ENG["protected_blind"]["n_total"] == 600


def test_cells_1_and_2_repeat_the_phase2_specs_and_cell_3_changes_only_the_target():
    p2 = {run_id_p2(s): s for s in stage_b_specs(ENG, [110])}
    for s in main_specs(P3, ENG, [110]):
        tw = phase2_twin(s, P3)
        if tw is None:
            assert s["target"] == "Exploits" and s["dataset"] == "unsw_nb15"
            c2 = spec3("c2", s["condition"], 110, P3, ENG)
            assert {k: v for k, v in s.items() if k not in ("analysis", "target")} == \
                   {k: v for k, v in c2.items() if k not in ("analysis", "target")}
        else:
            assert p2[run_id_p2(tw)] == tw


# ----------------------------------------------------------------------------- C3 and C2

def test_c3_reproduces_stored_phase2_runs():
    ok, msg = check_c3(P3)
    assert ok, msg


@pytest.mark.parametrize("cell", ["c1", "c3"])
def test_c2_short_stream_bit_identical(cell):
    s = {**spec3(cell, "A", 100, P3, ENG), "n_windows": SHORT}
    a, _ = run_engine(s, ENG)
    b, _ = run_engine(s, ENG)
    assert same_run(as_stored(a), as_stored(b), [])


def test_blind_memory_is_the_same_under_N_A_and_Nprime():
    common = common_p3(ENG)
    df = load_stream_table("unsw_nb15")
    infos, mems = [], []
    for cond, plc in (("N", False), ("A", False), ("N", True)):
        s = {**spec3("c3", cond, 100, P3, ENG, placebo=plc), "n_windows": SHORT}
        _, _, blind, info = build_stream_p2(s, common, ENG, df)
        infos.append(info)
        mems.append(np.ascontiguousarray(blind.X).tobytes())
    assert infos[0] == infos[1] == infos[2] and mems[0] == mems[1] == mems[2]
    assert infos[0]["n"] == sum(infos[0]["quotas"].values()) <= 600


# ----------------------------------------------------------------------------- decision rule and statistics

def test_decision_rule():
    assert A3.decide(True, True, "not needed") == "confirmed"
    assert A3.decide(True, True, "passes") == "confirmed"
    assert A3.decide(True, False, "passes") == "not confirmed"
    assert A3.decide(False, True, "not needed") == "not confirmed"
    assert A3.decide(True, True, "fails") == "not interpretable (training noise)"


def test_stats_helpers_for_h5():
    assert A2.min_p_check(20, 3, 0.05) == pytest.approx(2.0 ** -20)
    p, m = A2.wilcoxon_p(-np.arange(1, 21, dtype=float) / 100, "less")       # every Damage well below 0.10
    assert m == "exact" and p == pytest.approx(2.0 ** -20)
    p, m = A2.wilcoxon_p(np.full(20, -0.10), "less")                          # Damage 0 on every seed: ties
    assert m == "approx" and p < 0.05 / 3
    assert np.allclose(A2.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_analysis_pipeline_runs_end_to_end_on_fixture_values(tmp_path, monkeypatch):
    """Code check only: random fixture values (never data, never reported) pass through every analysis step, the Holm
    families have the registered sizes, and the report and figure are written (to a temporary folder)."""
    rng = np.random.default_rng(0)
    rows = []
    for s in main_specs(P3, ENG):
        cond = "Nprime" if s.get("model_seed_offset") else s["condition"]
        for p in s["policies"]:
            for t in (6, 26, 45, 50):
                rows.append({"analysis": s["analysis"], "dataset": s["dataset"], "learner": s["learner"],
                             "cond": cond, "policy": p, "seed": s["seed"], "window": t,
                             "old_recall_T": rng.uniform(0.5, 1), "bacc": rng.uniform(0.8, 1), "n_promotions": 3,
                             "n_poisoned_promotions": 1,
                             "blind_blocked_by": json.dumps(["x"]) if p == "protected_blind" and t == 50 else np.nan})
    df = pd.DataFrame(rows)
    real = P3_DIR / "REPORT_PHASE3.md"
    before = real.read_bytes() if real.exists() else None
    monkeypatch.setattr(A3, "P3_DIR", tmp_path)
    monkeypatch.setattr(A3, "FIG", tmp_path)
    ps = A3.per_seed(df, ENG)
    H, P = A3.hypotheses(ps, P3, ENG)
    assert len(H) == 6 and H.groupby("family").size().to_dict() == P3["hypothesis"]["holm_families"]
    assert len(P) == 1 and set(H.decision) <= set(A3.OUT)
    D = A3.descriptive(ps, df, P3, ENG)
    assert len(D["D8_damage_stall"]) == 10 + 11 + 11 and len(D["D10_point_minus_blind"]) == 3
    A3.fig_i(A3.setup_mpl(), D["D8_damage_stall"], P3, ENG)
    log = pd.DataFrame([{"status": "ok", "git_commit": "x", "prereg_sha256": "y", "prereg_commit": "z",
                         "frozen_sha256": "w"}])
    A3.report(H, P, D, log, P3, ENG)
    assert (tmp_path / "REPORT_PHASE3.md").exists() and (tmp_path / "figI_damage_vs_stall.pdf").exists()
    assert (real.read_bytes() if real.exists() else None) == before       # the real report is never touched
