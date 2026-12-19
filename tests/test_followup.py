"""Follow-up analyses (study protocol): the follow-up engine must reproduce Phase 1b exactly when no option is set,
and the new pieces (protected memory, F8 projection, run ids) must behave as declared."""
import json

import numpy as np
import pandas as pd
import pytest

from src.data import ROOT, load_meta, load_stream_table
from src.followup import (FollowEngine, Invariants, build_stream_fu, common_fu, grid_specs_fu, load_fu,
                          run_id_fu)

RAW_1B = ROOT / "results" / "1b" / "raw"
EDGE_1B = RAW_1B / "edge_iiotset_pool_lightgbm_A_C_rho0.05_s103.csv"


@pytest.mark.skipif(not EDGE_1B.exists(), reason="Phase 1b results not present")
def test_followup_engine_reproduces_phase1b_exactly():
    """Edge-IIoTset, primary setting, seed 103 (a damaged seed): every Phase 1b column, every policy, 50 windows."""
    common = common_fu()
    spec = {"dataset": "edge_iiotset", "stream": "pool", "learner": "lightgbm", "condition": "A", "mode": "C",
            "rho": 0.05, "seed": 103, "n_windows": 50, "policies": None}
    new = FollowEngine(spec, common).run()
    old = pd.read_csv(EDGE_1B)
    skip = {"t_policy_s", "t_candidate_train_s", "t_build_s"}
    cols = [c for c in old.columns if c not in skip]
    new = new[cols].reset_index(drop=True)
    new.to_csv(ROOT / "results" / "followup" / "_repro_tmp.csv", index=False)
    new = pd.read_csv(ROOT / "results" / "followup" / "_repro_tmp.csv")      # same dtypes as the stored file
    (ROOT / "results" / "followup" / "_repro_tmp.csv").unlink()
    assert list(new.columns) == cols
    assert len(new) == len(old)
    for c in cols:
        a, b = old[c], new[c]
        if pd.api.types.is_float_dtype(a) and pd.api.types.is_float_dtype(b):
            assert np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True, rtol=0, atol=1e-12), c
        else:
            assert a.astype(str).tolist() == b.astype(str).tolist(), c


def test_protected_memory_is_disjoint_from_evaluation_memory():
    common = common_fu()
    fu = load_fu()
    T = fu["targets"]["edge_iiotset"]["T"]
    spec = {"dataset": "edge_iiotset", "seed": 100, "n_windows": 2, "condition": "N", "mode": None, "rho": 0.0,
            "target": T, "online": ["hat"]}
    b, prot = build_stream_fu(spec, common, load_stream_table("edge_iiotset"))
    assert len(prot) == fu["f11"]["n_target"] + fu["f11"]["n_other"]
    assert int((prot.fam == b.target_code).sum()) == fu["f11"]["n_target"]
    h = lambda X: {r.tobytes() for r in X}
    assert not (h(prot.X) & h(b.memory.X))                  # no shared flow (vectors are unique after dedupe)


@pytest.mark.parametrize("ds", ["cse_cic_ids2018", "cicids2017", "edge_iiotset"])
def test_projection_yields_feasible_flows(ds):
    """Convex mixes of genuine T and benign flows break invariants; after projection none remain."""
    meta = load_meta(ds)
    df = load_stream_table(ds)
    tr = df[df["role"].astype(str) == "train"]
    X = tr[meta["features"]].to_numpy(np.float32)
    inv = Invariants(ds, meta, X, 0.01)
    rng = np.random.default_rng(0)
    fam = tr["family"].to_numpy()
    T = load_fu()["targets"][ds]["T"]
    A = X[rng.choice(np.flatnonzero(fam == T), 2000)]
    B = X[rng.choice(np.flatnonzero(fam == "benign"), 2000)]
    ctrl = rng.random(X.shape[1]) < 0.5
    mix = A.copy()
    mix[:, ctrl] = 0.7 * B[:, ctrl] + 0.3 * A[:, ctrl]
    mix[:, inv.is_int] = np.round(mix[:, inv.is_int])
    before = inv.check(mix)["any"].mean()
    P = inv.project(mix, onehot_scores=0.7 * B + 0.3 * A)
    after = inv.check(P, projected=True)
    assert after["any"].sum() == 0, {k: int(v.sum()) for k, v in after.items()}
    if ds != "edge_iiotset" or inv.onehot:
        assert before > 0


def test_followup_grid_is_complete_and_ids_unique():
    specs = grid_specs_fu()
    ids = [run_id_fu(s) for s in specs]
    assert len(ids) == len(set(ids))
    counts = pd.Series([s["analysis"] for s in specs]).value_counts().to_dict()
    assert counts == {"F0": 210, "F1": 240, "F2": 100, "F3": 40, "F4": 120, "F6": 20, "F7": 60, "F8": 50}
    assert all(s["seed"] in range(100, 110) for s in specs)
