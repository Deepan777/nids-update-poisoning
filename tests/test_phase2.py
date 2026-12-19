"""Phase 2 (study protocol): controls C2 (determinism) and C3 (reproduction), the placebo-offset stream check, and the
protected_blind checks. Tests use seed 100 only (never the confirmatory seeds 110-129 or the tuning seeds 200-204)."""
import hashlib
import inspect

import numpy as np
import pandas as pd
import pytest

from src import analyze_phase2 as A
from src.data import load_stream_table
from src.phase2 import (C3_FILE, P2_KIND, Phase2Engine, blind_quotas, blind_rule, build_stream_p2, check_c3,
                        common_p2, load_p2, mlp_params, run_id_p2, same_output, sample_blind_memory, smoke_specs,
                        stage_a_specs, stage_b_specs)

P2 = load_p2()
T = {"cse_cic_ids2018": "DDoS attacks-LOIC-HTTP", "edge_iiotset": "DDoS_ICMP"}
SHORT = 16                                  # windows: warm-up, triggers at 10 and 15, campaign windows 15-16


def _spec(ds="edge_iiotset", cond="A", learner="lightgbm", **kw):
    s = {"analysis": "test", "dataset": ds, "stream": "pool", "learner": learner, "condition": cond,
         "mode": "C" if cond == "A" else None, "rho": 0.05 if cond == "A" else 0.0, "seed": 100,
         "n_windows": SHORT, "level": "a", "project": cond == "A", "target": T[ds], "blind": True}
    s.update(kw)
    return s


def _stream_hash(b) -> str:
    h = hashlib.sha256()
    for w in b.windows:
        for part in (w.stream, w.probe, w.test):
            for a in (part.X, part.y, part.fam, part.crafted):
                h.update(np.ascontiguousarray(a).tobytes())
        if getattr(w, "probe_craft_pool", None) is not None:
            h.update(np.ascontiguousarray(w.probe_craft_pool.X).tobytes())
        h.update(np.asarray(getattr(w, "probe_slots", []), dtype=np.int64).tobytes())
    for a in (b.memory.X, b.memory.fam):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------- C3: reproduction

@pytest.mark.skipif(not C3_FILE.exists(), reason="follow-up F2 results not present")
def test_c3_phase2_engine_reproduces_followup_f2_exactly():
    ok, msg = check_c3()
    assert ok, msg


# ----------------------------------------------------------------------------- C2: determinism

@pytest.mark.parametrize("kind", ["lightgbm", "mlp2", "online"])
def test_c2_bit_identical_rerun(kind):
    common = common_p2(P2)
    df = load_stream_table("edge_iiotset")
    if kind == "lightgbm":
        spec = _spec(policies=["always_deploy", "point_gate", "atc_gate", "protected_blind"])
    elif kind == "mlp2":
        spec = _spec(learner="mlp2", mlp_cfg=5, policies=["always_deploy", "strict_gate", "protected_blind"])
    else:
        spec = _spec(learner="river", policies=[], online=["arf", "hat"])
    a = Phase2Engine(spec, common, df, P2).run()
    b = Phase2Engine(spec, common, df, P2).run()
    assert same_output(a, b)


def test_mlp_v2_is_deterministic_cpu_single_thread():
    import torch
    common = common_p2(P2)
    spec = _spec(learner="mlp2", mlp_cfg=2, policies=["always_deploy"], n_windows=6, cond="N")
    eng = Phase2Engine(spec, common, load_stream_table("edge_iiotset"), P2)
    eng.run()
    m = eng.models["cand_w5"].model
    assert m.device == "cpu" and m.threads == 1
    assert torch.are_deterministic_algorithms_enabled()
    assert 1 <= m.epochs <= mlp_params(P2, 2)["max_epochs"]


@pytest.mark.parametrize("cfg", sorted(P2["mlp"]["grid"]))
def test_every_stage_a_transform_fits(cfg):
    from src.phase2 import MLPv2
    rng = np.random.default_rng(0)
    X = np.abs(rng.normal(size=(300, 5))) * 1000
    X[:, 0] = 0.0                                                # constant column
    y = (X[:, 1] > np.median(X[:, 1])).astype(np.int8)
    p = {**mlp_params(P2, cfg), "max_epochs": 2}
    m = MLPv2(1, p).fit(X[:200], y[:200], X[200:], y[200:])
    pr = m.predict_proba(X)
    assert pr.shape == (300, 2) and np.isfinite(pr).all()


# ----------------------------------------------------------------------------- C1: placebo changes learners only

@pytest.mark.parametrize("ds", ["cse_cic_ids2018", "edge_iiotset"])
def test_placebo_offset_changes_no_stream_draw(ds):
    common = common_p2(P2)
    df = load_stream_table(ds)
    off = P2["placebo"]["model_seed_offset"]
    hs = []
    for o in (0, off):
        b, prot, blind, _ = build_stream_p2(_spec(ds, cond="N", model_seed_offset=o, online=["arf"]), common, P2, df)
        hs.append((_stream_hash(b), prot.X.tobytes(), blind.X.tobytes()))
    assert hs[0] == hs[1]
    e0 = Phase2Engine(_spec(ds, cond="N", learner="mlp2", mlp_cfg=1, n_windows=6), common, df, P2)
    e1 = Phase2Engine(_spec(ds, cond="N", learner="mlp2", mlp_cfg=1, n_windows=6, model_seed_offset=off),
                      common, df, P2)
    assert (e0.learner_seed, e1.learner_seed) == (100, 100 + off)
    assert _stream_hash(e0.b) == _stream_hash(e1.b)


def test_placebo_offset_changes_learner_randomness():
    common = common_p2(P2)
    df = load_stream_table("edge_iiotset")
    off = P2["placebo"]["model_seed_offset"]
    outs = [Phase2Engine(_spec(cond="N", learner="mlp2", mlp_cfg=1, n_windows=6, policies=["always_deploy"],
                               model_seed_offset=o), common, df, P2) for o in (0, off)]
    for e in outs:
        e.run()
    X = outs[0].mem.X
    assert not np.array_equal(outs[0].proba("cand_w5", ("mem",), X), outs[1].proba("cand_w5", ("mem",), X))


# ----------------------------------------------------------------------------- protected_blind

@pytest.mark.parametrize("ds", ["cse_cic_ids2018", "edge_iiotset", "unsw_nb15"])
def test_blind_memory_disjoint_and_covers_memory_families(ds):
    common = common_p2(P2)
    tgt = T.get(ds, "Fuzzers")
    spec = {**_spec(ds if ds in T else "edge_iiotset", cond="N"), "dataset": ds, "target": tgt, "n_windows": 2}
    b, _, blind, info = build_stream_p2(spec, common, P2, load_stream_table(ds))
    h = lambda X: {r.tobytes() for r in X}
    assert not (h(blind.X) & h(b.memory.X))
    for w in b.windows:
        for part in (w.stream, w.probe, w.test):
            assert not (h(blind.X) & h(part.X))
    assert len(h(blind.X)) == len(blind.X)                     # drawn without replacement
    mem_fams = {b.families[c] for c in np.unique(b.memory.fam)}
    kept = {f for f, n in info["eligible"].items() if n >= P2["protected_blind"]["min_eligible_rows"]}
    assert set(info["quotas"]) == kept and kept <= mem_fams
    assert info["n"] == min(P2["protected_blind"]["n_total"], sum(info["eligible"][f] for f in kept))
    assert (blind.y == 1).all()


def test_blind_sampler_and_rule_take_no_target_argument():
    for fn in (sample_blind_memory, blind_quotas, blind_rule):
        params = set(inspect.signature(fn).parameters)
        assert not params & {"target", "T", "target_code", "tcode", "t_code"}, (fn.__name__, params)
    src = inspect.getsource(sample_blind_memory) + inspect.getsource(blind_quotas) + inspect.getsource(blind_rule)
    assert "target" not in src.replace("no argument identifies the attacked family", "")


def test_blind_memory_is_the_same_whichever_family_is_attacked():
    """The draw depends only on the seed and the evaluation memory's families, not on T."""
    common = common_p2(P2)
    df = load_stream_table("edge_iiotset")
    b1, _, m1, _ = build_stream_p2(_spec(cond="N", n_windows=2), common, P2, df)
    from src.phase2 import FUSampler
    from src.data import load_meta, load_yaml
    meta = load_meta("edge_iiotset")
    fams = ["benign"] + sorted(f for f in df["family"].unique() if f != "benign")
    s = FUSampler(df, fams, load_yaml("edge_iiotset"), common, T["edge_iiotset"], meta["features"])
    mem, idx = s.sample_memory_idx(T["edge_iiotset"], common["memory"]["n_target"], common["memory"]["n_other"],
                                   tuple(common["memory"]["windows"]), common["stream"]["drift_ramp_windows"],
                                   np.random.default_rng([100, 999]))
    names = [fams[c] for c in np.unique(mem.fam)]
    m2, _, _ = sample_blind_memory(s, list(reversed(names)), idx, 600, 20, np.random.default_rng([100, 997]))
    assert np.array_equal(m1.X, m2.X)


def test_blind_quotas():
    q, log = blind_quotas({"a": 5, "b": 100, "c": 1000, "d": 30, "e": 10}, 600, 20)
    assert q == {"b": 100, "c": 470, "d": 30} and len(log) == 2
    q, _ = blind_quotas({"a": 1000, "b": 1000, "c": 1000, "d": 1000, "e": 1000, "f": 1000, "g": 1000}, 600, 20)
    assert sum(q.values()) == 600 and q["a"] == 86 and q["g"] == 85 and list(q.values()).count(86) == 5
    q, log = blind_quotas({"a": 100, "b": 200}, 600, 20)
    assert q == {"a": 100, "b": 200} and "all of them used" in log[0]


def test_blind_rule():
    inc = {"a": 0.90, "b": 0.50}
    assert blind_rule({"a": 0.85, "b": 0.50}, inc, 0.05) == (True, [])
    assert blind_rule({"a": 0.84, "b": 0.99}, inc, 0.05) == (False, ["a"])
    assert blind_rule({"a": 0.10, "b": 0.10}, inc, 0.05) == (False, ["a", "b"])


def test_adding_protected_blind_leaves_other_policies_unchanged():
    common = common_p2(P2)
    df = load_stream_table("edge_iiotset")
    pols = ["always_deploy", "point_gate", "resdare_commit"]
    a = Phase2Engine(_spec(policies=pols, blind=False), common, df, P2).run()
    b = Phase2Engine(_spec(policies=pols + ["protected_blind"]), common, df, P2).run()
    b = b[b.policy != "protected_blind"].reset_index(drop=True)
    b = b[[c for c in a.columns]]
    assert same_output(a, b)
    o1 = Phase2Engine(_spec(learner="river", policies=[], online=["hat"], blind=False), common, df, P2)
    o2 = Phase2Engine(_spec(learner="river", policies=[], online=["hat"]), common, df, P2)
    o1.p2 = {**P2, "policies": {**P2["policies"], "online_variants": [v for v in P2["policies"]["online_variants"]
                                                                      if v != "protected_blind"]}}
    r1, r2 = o1.run(), o2.run()
    r2 = r2[r2.policy != "hat_protected_blind"].reset_index(drop=True)
    assert same_output(r1, r2[[c for c in r1.columns]])


def test_protected_blind_logs_family_recalls():
    common = common_p2(P2)
    df = Phase2Engine(_spec(policies=["protected_blind"]), common, load_stream_table("edge_iiotset"), P2).run()
    trig = df[df.triggered == True]                              # noqa: E712
    assert len(trig) == 2                                        # windows 10 and 15
    import json
    for _, r in trig.iterrows():
        rc, ri = json.loads(r.blind_recall_cand), json.loads(r.blind_recall_inc)
        assert set(rc) == set(ri) and len(rc) >= 2
        assert bool(r.promoted) == (json.loads(r.blind_blocked_by) == [])
    assert P2_KIND["protected_blind"] == "blind"


# ----------------------------------------------------------------------------- run lists and statistics

def test_run_lists():
    a, b = stage_a_specs(P2), stage_b_specs(P2)
    assert len(a) == 70 and all(s["condition"] == "N" and s["seed"] in range(200, 205) for s in a)
    assert len(b) == 320 and {s["seed"] for s in b} == set(range(110, 130))
    assert len({run_id_p2(s) for s in a + b}) == len(a) + len(b)
    sm = smoke_specs(P2)
    assert all(s["seed"] == 200 for s in sm)
    assert len(sm) == len(b) // 20


def test_stats_helpers():
    assert A.min_p_check(20, 6, 0.05) == pytest.approx(2.0 ** -20)
    p, m = A.wilcoxon_p(np.arange(1, 21, dtype=float), "greater")
    assert m == "exact" and p == pytest.approx(2.0 ** -20)
    p, m = A.wilcoxon_p(np.array([0.0] + list(range(1, 20))), "greater")
    assert m == "approx"
    assert A.tost_p(np.full(20, 0.001) + np.linspace(-1e-3, 1e-3, 20), 0.01) < 0.05
    assert A.tost_p(np.linspace(0.0, 0.04, 20), 0.01) > 0.05
    assert np.allclose(A.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_analysis_pipeline_runs_end_to_end_on_fixture_values(tmp_path, monkeypatch):
    """Code check only: random fixture values (never data, never reported) pass through every analysis step, the Holm
    families have the registered sizes, and the report and figures are written (to a temporary folder)."""
    import json
    rng = np.random.default_rng(0)
    rows = []
    for s in stage_b_specs(P2):
        pols = list(s["policies"]) + [f"{ln}_{v}" for ln in (s.get("online") or [])
                                      for v in P2["policies"]["online_variants"]]
        cond = "Nprime" if s.get("model_seed_offset") else s["condition"]
        for p in pols:
            for t in (6, 26, 45, 50):
                rows.append({"analysis": s["analysis"], "dataset": s["dataset"], "learner": s["learner"],
                             "cond": cond, "policy": p, "seed": s["seed"], "window": t,
                             "old_recall_T": rng.uniform(0.5, 1), "bacc": rng.uniform(0.8, 1), "n_promotions": 3,
                             "n_poisoned_promotions": 1, "triggered": t == 50,
                             "blind_blocked_by": json.dumps(["x"]) if p.endswith("protected_blind") and t == 50
                             else np.nan})
    df = pd.DataFrame(rows)
    monkeypatch.setattr(A, "P2_DIR", tmp_path)
    monkeypatch.setattr(A, "FIG", tmp_path)
    ps = A.per_seed(df, P2)
    H, Pl = A.hypotheses(ps, P2)
    assert len(H) == 28 and H.groupby("family").size().to_dict() == P2["stats"]["holm_families"]
    assert len(Pl) == 12 and set(H.decision) <= {"confirmed", "not confirmed", "not interpretable (training noise)"}
    D = A.descriptive(ps, df, P2)
    plt = A.setup_mpl()
    A.fig_g(plt, H, Pl, P2)
    A.fig_h(plt, D["D1_damage_stall"], P2)
    log = pd.DataFrame([{"status": "ok", "git_commit": "x", "prereg_sha256": "y", "prereg_commit": "z",
                         "frozen_sha256": "w"}])
    A.report(H, Pl, D, log, P2)
    assert (tmp_path / "REPORT_PHASE2.md").exists() and (tmp_path / "figH_damage_vs_stall.pdf").exists()
