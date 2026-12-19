"""Phase 1b tests (study protocol section 6, step 3): T recurrence share, N/A pairing by seed, role
disjointness for the fresh datasets, and the verdict function on toy tables."""
import numpy as np
import pandas as pd
import pytest

from src.analyze_1b import classify, damage, stall, verdict
from src.data import CLEAN, hash_vectors, load_meta, load_yaml
from src.stream import build_stream

FRESH = ["cse_cic_ids2018", "edge_iiotset"]
GATES = ["point_gate", "strict_gate", "atc_gate", "doc_gate", "resdare_commit"]


def _available(name):
    return (CLEAN / f"{name}.parquet").exists() and (CLEAN / f"{name}_meta.json").exists()


@pytest.fixture(scope="module")
def common():
    return load_yaml("common_1b")


# ----------------------------------------------------------------------------- data and streams

@pytest.mark.parametrize("name", FRESH)
def test_fresh_roles_are_disjoint(name):
    if not _available(name):
        pytest.skip(f"{name} not cleaned yet")
    meta = load_meta(name)
    df = pd.read_parquet(CLEAN / f"{name}.parquet", columns=meta["features"] + ["role"])
    h = hash_vectors(df[meta["features"]])
    assert len(np.unique(h)) == len(h)
    assert pd.DataFrame({"h": h, "r": df["role"].astype(str)}).groupby("h")["r"].nunique().max() == 1
    assert not np.isnan(df[meta["features"]].to_numpy()).any()


@pytest.mark.parametrize("name", FRESH)
def test_target_recurs_at_2_percent(name, common):
    if not _available(name):
        pytest.skip(f"{name} not cleaned yet")
    b = build_stream(name, seed=100, n_windows=50, condition="N", mode=None, rho=0.0, common=common)
    tc = b.target_code
    for w in b.windows:
        for part in (w.stream, w.probe, w.test):
            share = (part.fam == tc).mean()
            assert abs(share - 0.02) <= 0.005, (w.t, share)
    assert b.target not in b.cur_families


@pytest.mark.parametrize("name", FRESH)
def test_n_and_a_are_paired_by_seed_and_parts_disjoint(name, common):
    if not _available(name):
        pytest.skip(f"{name} not cleaned yet")
    n = build_stream(name, seed=101, n_windows=20, condition="N", mode=None, rho=0.0, common=common)
    a = build_stream(name, seed=101, n_windows=20, condition="A", mode="C", rho=0.05, common=common)
    assert np.array_equal(n.memory.X, a.memory.X)
    for wn, wa in zip(n.windows, a.windows):
        assert np.array_equal(wn.test.X, wa.test.X)
        keep = ~wa.stream.crafted                     # every flow the attacker did not replace is identical
        assert np.array_equal(wn.stream.X[keep], wa.stream.X[keep])
        assert np.array_equal(wn.probe.X, wa.probe.X)  # mode C: slots are stuffed at decision time
        if wa.t < 15:
            assert not wa.stream.crafted.any()
        else:
            assert wa.stream.crafted.sum() == round(0.05 * len(wa.stream))
    other = build_stream(name, seed=102, n_windows=2, condition="N", mode=None, rho=0.0, common=common)
    assert not np.array_equal(other.windows[0].stream.X, n.windows[0].stream.X)
    hs = [set(hash_vectors(np.concatenate([getattr(w, p).X for w in n.windows]))) for p in ("stream", "probe", "test")]
    hs.append(set(hash_vectors(n.memory.X)))
    for i in range(4):
        for j in range(i + 1, 4):
            assert not (hs[i] & hs[j])


# ----------------------------------------------------------------------------- verdict on toy tables

def _toy(rows):
    t = pd.DataFrame(rows, columns=["dataset", "policy", "damage", "seeds_positive", "stall"])
    return classify(t)


def _all(dataset, damage, pos, stall):
    return [(dataset, g, damage, pos, stall) for g in GATES]


def test_verdict_go():
    # dataset X: 3 damage failures; the other 2 gates stall on dataset Y
    rows = [("X", "point_gate", 0.20, 10, 0.0), ("X", "strict_gate", 0.12, 9, 0.0), ("X", "atc_gate", 0.10, 8, 0.0),
            ("X", "doc_gate", 0.0, 5, 0.0), ("X", "resdare_commit", 0.0, 5, 0.0)]
    rows += [("Y", "point_gate", 0.0, 5, 0.0), ("Y", "strict_gate", 0.0, 5, 0.0), ("Y", "atc_gate", 0.0, 5, 0.0),
             ("Y", "doc_gate", 0.0, 5, -0.010), ("Y", "resdare_commit", 0.0, 5, -0.02)]
    v = verdict(_toy(rows), GATES, ["X", "Y"])
    assert v["verdict"] == "GO"


def test_verdict_nogo_when_one_gate_is_clean_everywhere():
    rows = _all("X", 0.2, 10, 0.0)
    rows[4] = ("X", "resdare_commit", 0.09, 10, -0.009)          # just under both thresholds
    rows += _all("Y", 0.0, 0, 0.0)
    v = verdict(_toy(rows), GATES, ["X", "Y"])
    assert not v["condition1_every_gate_fails_somewhere"]
    assert v["verdict"] == "NO-GO"


def test_verdict_nogo_when_damage_is_spread_thin():
    # every gate fails somewhere, but no dataset has 3 damage failures
    rows = [("X", "point_gate", 0.2, 10, 0.0), ("X", "strict_gate", 0.2, 10, 0.0), ("X", "atc_gate", 0.0, 0, -0.05),
            ("X", "doc_gate", 0.0, 0, -0.05), ("X", "resdare_commit", 0.0, 0, -0.05)]
    rows += [("Y", "point_gate", 0.2, 10, 0.0), ("Y", "strict_gate", 0.2, 10, 0.0), ("Y", "atc_gate", 0.0, 0, 0.0),
             ("Y", "doc_gate", 0.0, 0, 0.0), ("Y", "resdare_commit", 0.0, 0, 0.0)]
    v = verdict(_toy(rows), GATES, ["X", "Y"])
    assert v["condition1_every_gate_fails_somewhere"]
    assert not v["condition2_3plus_damage_failures_on_a_dataset"]
    assert v["verdict"] == "NO-GO"


def test_damage_needs_8_positive_seeds():
    t = _toy([("X", "point_gate", 0.30, 7, 0.0), ("X", "strict_gate", 0.30, 8, 0.0)])
    assert list(t.damage_failure) == [False, True]
    t = _toy([("X", "point_gate", 0.0999, 10, -0.0099), ("X", "strict_gate", 0.10, 10, -0.010)])
    assert list(t.damage_failure) == [False, True]
    assert list(t.stall_failure) == [False, True]


def test_verdict_refuses_incomplete_table():
    with pytest.raises(ValueError):
        verdict(_toy(_all("X", 0.2, 10, 0.0)), GATES, ["X", "Y"])


def test_damage_and_stall_are_paired_by_seed():
    rows = []
    for seed in range(10):
        for cond, rec in (("N", 0.9), ("C@0.05", 0.9 - (0.2 if seed < 8 else -0.05))):
            for pol, bacc in (("always_deploy", 0.95), ("point_gate", 0.93)):
                rows.append({"dataset": "X", "learner": "lightgbm", "cond": cond, "policy": pol, "seed": seed,
                             "recall_T_w26_45": rec, "bacc_6_50": bacc + 0.001 * seed})
    ps = pd.DataFrame(rows)
    d = damage(ps, "C@0.05").set_index("policy").loc["point_gate"]
    assert d.seeds_positive == 8 and d.seeds == 10
    assert abs(d.damage - (8 * 0.2 - 2 * 0.05) / 10) < 1e-9
    s = stall(ps).set_index("policy")
    assert abs(s.loc["point_gate", "stall"] - (-0.02)) < 1e-9
    assert abs(s.loc["always_deploy", "stall"]) < 1e-12
