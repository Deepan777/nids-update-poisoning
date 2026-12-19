import numpy as np
import pandas as pd

from src.data import (assign_roles, dedupe, encode_string_columns, hash_vectors, inf_to_nan_and_drop,
                      normalise_family, strip_columns)


def test_strip_columns():
    df = pd.DataFrame({" Flow Duration": [1], "﻿id ": [2], "Label ": ["x"]})
    assert list(strip_columns(df).columns) == ["Flow Duration", "id", "Label"]


def test_inf_replaced_and_nan_rows_dropped():
    df = pd.DataFrame({"a": [1.0, np.inf, 3.0, 4.0], "b": [1.0, 2.0, np.nan, -np.inf], "family": ["benign"] * 4})
    out, st = inf_to_nan_and_drop(df, ["a", "b"])
    assert len(out) == 1 and out["a"].iloc[0] == 1.0
    assert st["rows_with_inf"] == 2 and st["rows_dropped_nan_or_inf"] == 3


def test_family_mapping():
    s = pd.Series(["BENIGN", " DoS Hulk ", "Web Attack \x96 Brute Force", "Normal", "Exploits "])
    out = normalise_family(s, ["BENIGN", "Normal"]).tolist()
    assert out == ["benign", "DoS Hulk", "Web Attack - Brute Force", "benign", "Exploits"]


def test_dedupe_removes_exact_duplicates_and_handles_conflicts():
    df = pd.DataFrame({
        "a": [1, 1, 2, 3, 3, 4, 4, 4], "b": [0, 0, 0, 0, 0, 5, 5, 5],
        "family": ["benign", "benign", "X", "benign", "X", "X", "Y", "Y"],
    }).astype({"a": np.float32, "b": np.float32})
    out, st = dedupe(df, ["a", "b"])
    vecs = {(r.a, r.b): r.family for r in out.itertuples()}
    assert vecs == {(1, 0): "benign", (2, 0): "X", (4, 5): "Y"}     # (3,0) benign/attack conflict dropped
    assert st["benign_attack_conflict_rows_removed"] == 2
    assert st["attack_family_conflict_vectors_majority_relabelled"] == 1
    assert st["duplicate_rows_removed"] == 3


def test_negative_zero_counts_as_duplicate():
    h = hash_vectors(np.array([[0.0, 1.0], [-0.0, 1.0]], dtype=np.float32))
    assert h[0] == h[1]


def test_assign_roles_covers_every_row_once_and_is_stratified():
    df = pd.DataFrame({"family": ["benign"] * 1000 + ["X"] * 200})
    r = assign_roles(df, {"train": 0.65, "probe": 0.10, "test": 0.15, "memory": 0.10}, seed=1)
    assert r.notna().all()
    counts = pd.crosstab(df["family"], r)
    assert counts.loc["benign", "train"] == 650 and counts.loc["X", "memory"] == 20


def test_encode_string_columns():
    df = pd.DataFrame({"depth": ["-", "1", "2"], "proto": ["tcp", "udp", "tcp"]})
    out, m = encode_string_columns(df, ["depth", "proto"])
    assert out["depth"].tolist() == [-1.0, 1.0, 2.0]
    assert out["proto"].tolist() == [0.0, 1.0, 0.0]
    assert m["proto"]["categories"] == ["tcp", "udp"]
