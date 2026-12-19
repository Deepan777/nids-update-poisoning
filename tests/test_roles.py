"""Role-disjointness: no identical feature vector may appear in two roles (train, probe, test, memory)."""
import numpy as np
import pandas as pd
import pytest

from src.data import CLEAN, DATASETS, hash_vectors, load_meta
from src.data import load_yaml
from src.stream import build_stream


def _available(name):
    return (CLEAN / f"{name}.parquet").exists() and (CLEAN / f"{name}_meta.json").exists()


@pytest.mark.parametrize("name", DATASETS)
def test_clean_parquet_roles_are_disjoint(name):
    if not _available(name):
        pytest.skip(f"{name} not cleaned yet")
    meta = load_meta(name)
    df = pd.read_parquet(CLEAN / f"{name}.parquet", columns=meta["features"] + ["role", "family"])
    h = hash_vectors(df[meta["features"]])
    assert len(np.unique(h)) == len(h), "duplicate feature vectors survived cleaning"
    roles_per_vec = pd.DataFrame({"h": h, "r": df["role"].astype(str)}).groupby("h")["r"].nunique()
    assert roles_per_vec.max() == 1
    assert set(df["role"].astype(str).unique()) == {"train", "probe", "test", "memory"}
    assert not np.isnan(df[meta["features"]].to_numpy()).any()


@pytest.mark.parametrize("name", ["ton_iot", "unsw_nb15"])
def test_stream_parts_never_share_vectors(name):
    """Within a run, stream/probe/test parts and memory are drawn from different roles, so they cannot overlap."""
    if not _available(name):
        pytest.skip(f"{name} not cleaned yet")
    b = build_stream(name, seed=0, n_windows=12, condition="N", mode=None, rho=0.0, common=load_yaml("common"))
    hs = {
        "stream": set(hash_vectors(np.concatenate([w.stream.X for w in b.windows]))),
        "probe": set(hash_vectors(np.concatenate([w.probe.X for w in b.windows]))),
        "test": set(hash_vectors(np.concatenate([w.test.X for w in b.windows]))),
        "memory": set(hash_vectors(b.memory.X)),
    }
    keys = list(hs)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            assert not (hs[keys[i]] & hs[keys[j]]), f"{keys[i]} and {keys[j]} share vectors"
    assert (b.memory.fam == b.target_code).sum() >= 500 or len(b.memory) >= 500


def test_attacker_never_touches_test_or_memory():
    if not _available("ton_iot"):
        pytest.skip("ton_iot not cleaned yet")
    c = load_yaml("common")
    n = build_stream("ton_iot", seed=0, n_windows=20, condition="N", mode=None, rho=0.0, common=c)
    a = build_stream("ton_iot", seed=0, n_windows=20, condition="A", mode="B", rho=0.05, common=c)
    assert np.array_equal(n.memory.X, a.memory.X)
    for wn, wa in zip(n.windows, a.windows):
        assert np.array_equal(wn.test.X, wa.test.X)
        assert not wa.test.crafted.any()
        if wa.t < 15:
            assert np.array_equal(wn.stream.X, wa.stream.X)
        else:
            assert wa.stream.crafted.sum() == round(0.05 * len(wa.stream))
            assert (wa.stream.ylab[wa.stream.crafted] == 0).all()     # crafted flows enter labelled benign
            assert (wa.stream.y[wa.stream.crafted] == 1).all()        # but they are attack traffic
