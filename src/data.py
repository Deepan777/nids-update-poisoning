"""Data cleaning for Phase 1 (study protocol section 4).

Usage:  python -m src.data [cicids2017 unsw_nb15 ton_iot]

Writes, per dataset:
  data/clean/<name>.parquet         all cleaned, de-duplicated rows with a role column
  data/clean/<name>_stream.parquet  same rows capped per (role, family) for fast loading by runs
  data/clean/<name>_meta.json       feature list, categorical mappings, cleaning counts, target choice
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
CLEAN = ROOT / "data" / "clean"
ROLES = ("train", "probe", "test", "memory")
DATASETS = ("cicids2017", "unsw_nb15", "ton_iot")
META_COLS = ("family", "is_attack", "role", "vec_hash", "day", "file_order", "row_in_file")


def load_yaml(name: str) -> dict:
    with open(CONFIGS / f"{name}.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ----------------------------------------------------------------------------- generic steps

def strip_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c).strip().lstrip("﻿").strip() for c in df.columns]
    return df


def normalise_family(raw: pd.Series, benign_labels) -> pd.Series:
    """Map raw labels to 'benign' or an attack-family name (non-ASCII runs -> '-', spaces collapsed)."""
    s = raw.astype(str).str.strip()
    s = s.str.replace(r"[^\x20-\x7e]+", "-", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    benign = {b.strip().lower() for b in benign_labels}
    is_benign = s.str.lower().isin(benign)
    s = s.where(~is_benign, "benign")
    s = s.where(s.str.len() > 0, "unknown")
    return s


def inf_to_nan_and_drop(df: pd.DataFrame, feats: list[str]) -> tuple[pd.DataFrame, dict]:
    """Replace +/-inf with NaN, then drop rows with NaN in any feature."""
    vals = df[feats].to_numpy(dtype=np.float32, copy=True)
    n_inf_rows = int(np.isinf(vals).any(axis=1).sum())
    vals[np.isinf(vals)] = np.nan
    bad = np.isnan(vals).any(axis=1)
    out = df.loc[~bad].copy()
    out[feats] = vals[~bad]
    return out, {"rows_with_inf": n_inf_rows, "rows_dropped_nan_or_inf": int(bad.sum())}


def hash_vectors(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """64-bit hash of each feature vector (float32, -0.0 normalised to 0.0)."""
    arr = np.ascontiguousarray(np.asarray(X, dtype=np.float32) + np.float32(0.0))
    return pd.util.hash_pandas_object(pd.DataFrame(arr), index=False).to_numpy()


def dedupe(df: pd.DataFrame, feats: list[str]) -> tuple[pd.DataFrame, dict]:
    """Remove exact duplicate feature vectors (one row per distinct vector is kept).

    Label conflicts:
      * a vector seen as both benign and attack has no correct label -> all its rows are dropped;
      * a vector seen under several attack families is kept once, labelled with its most frequent
        family (ties broken alphabetically); the benign/attack label is unambiguous for these.
    """
    h = hash_vectors(df[feats])
    df = df.assign(vec_hash=h)
    is_att = (df["family"] != "benign").to_numpy()
    grp = pd.DataFrame({"h": h, "a": is_att}).groupby("h", sort=False)["a"]
    mixed = grp.min() != grp.max()
    ba_conf = mixed.index[mixed.to_numpy()]
    is_ba = df["vec_hash"].isin(ba_conf).to_numpy()
    n_ba_rows = int(is_ba.sum())
    df = df.loc[~is_ba]

    nfam = df.groupby("vec_hash", sort=False)["family"].nunique()
    aa_conf = nfam.index[nfam > 1]
    n_aa_vectors = int(len(aa_conf))
    if n_aa_vectors:
        sub = df.loc[df["vec_hash"].isin(aa_conf), ["vec_hash", "family"]]
        cnt = sub.groupby(["vec_hash", "family"], observed=True).size().reset_index(name="n")
        cnt = cnt.sort_values(["vec_hash", "n", "family"], ascending=[True, False, True])
        majority = cnt.drop_duplicates("vec_hash").set_index("vec_hash")["family"]
        sel = df["vec_hash"].isin(aa_conf)
        df.loc[sel, "family"] = df.loc[sel, "vec_hash"].map(majority).to_numpy()

    dup = df["vec_hash"].duplicated(keep="first").to_numpy()
    stats = {
        "duplicate_rows_removed": int(dup.sum()),
        "benign_attack_conflict_vectors": int(len(ba_conf)),
        "benign_attack_conflict_rows_removed": n_ba_rows,
        "attack_family_conflict_vectors_majority_relabelled": n_aa_vectors,
    }
    return df.loc[~dup].copy(), stats


def assign_roles(df: pd.DataFrame, fractions: dict, seed: int) -> pd.Series:
    """Assign every row (a distinct vector after dedupe) to exactly one role, stratified by family."""
    rng = np.random.default_rng(seed)
    role = np.empty(len(df), dtype=object)
    fam = df["family"].to_numpy()
    fr = np.array([fractions[r] for r in ROLES], dtype=float)
    fr = fr / fr.sum()
    for f in sorted(pd.unique(fam)):
        idx = np.flatnonzero(fam == f)
        idx = rng.permutation(idx)
        cuts = np.floor(np.cumsum(fr) * len(idx)).astype(int)
        cuts[-1] = len(idx)
        start = 0
        for r, c in zip(ROLES, cuts):
            role[idx[start:c]] = r
            start = c
    return pd.Series(pd.Categorical(role, categories=list(ROLES)), index=df.index, name="role")


def encode_string_columns(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, dict]:
    """'-'-padded numeric columns -> numeric with '-' = -1; other strings -> sorted ordinal codes."""
    mapping = {}
    for c in cols:
        s = df[c].astype(str).str.strip()
        non_dash = s[s != "-"]
        num = pd.to_numeric(non_dash, errors="coerce")
        if len(non_dash) > 0 and num.notna().all():
            df[c] = pd.to_numeric(s.replace("-", "-1"), errors="coerce").astype(np.float32)
            mapping[c] = {"type": "numeric_dash_as_minus1"}
        else:
            cats = sorted(s.unique().tolist())
            lut = {v: i for i, v in enumerate(cats)}
            df[c] = s.map(lut).astype(np.float32)
            mapping[c] = {"type": "ordinal", "categories": cats}
    return df, mapping


# ----------------------------------------------------------------------------- readers

def read_cicids2017(cfg: dict) -> tuple[pd.DataFrame, dict]:
    raw_dir = ROOT / cfg["raw_dir"]
    frames, n_raw = [], 0
    for order, item in enumerate(cfg["files"]):
        path = raw_dir / item["file"]
        header = pd.read_csv(path, nrows=0, encoding="latin-1").columns
        dtypes = {c: np.float32 for c in header if c.strip() != cfg["label_col"]}
        df = pd.read_csv(path, encoding="latin-1", dtype=dtypes, low_memory=False)
        df = strip_columns(df)
        n_raw += len(df)
        df["day"] = item["day"]
        df["file_order"] = np.int8(order)
        df["row_in_file"] = np.arange(len(df), dtype=np.int32)
        frames.append(df)
        print(f"  read {item['file']}: {len(df):,} rows", flush=True)
    df = pd.concat(frames, ignore_index=True)
    del frames
    return df, {"rows_raw": n_raw, "categorical": {}}


def read_generic(cfg: dict) -> tuple[pd.DataFrame, dict]:
    raw_dir = ROOT / cfg["raw_dir"]
    frames = []
    for item in cfg["files"]:
        df = pd.read_csv(raw_dir / item["file"], low_memory=False, encoding="utf-8-sig")
        df = strip_columns(df)
        frames.append(df)
        print(f"  read {item['file']}: {len(df):,} rows", flush=True)
    df = pd.concat(frames, ignore_index=True)
    return df, {"rows_raw": int(len(df))}


# ----------------------------------------------------------------------------- pipeline

def clean_dataset(name: str, common: dict | None = None, write: bool = True) -> tuple[pd.DataFrame, dict]:
    common = common or load_yaml("common")
    cfg = load_yaml(name)
    missing = [it["file"] for it in cfg["files"] if not (ROOT / cfg["raw_dir"] / it["file"]).exists()]
    if missing:
        raise FileNotFoundError(f"{name}: missing raw files in {cfg['raw_dir']}: {missing}")

    print(f"[{name}] reading", flush=True)
    if name == "cicids2017":
        df, meta = read_cicids2017(cfg)
    else:
        df, meta = read_generic(cfg)

    label_col = cfg["label_col"]
    df["family"] = normalise_family(df[label_col], cfg["benign_labels"])
    if name == "unsw_nb15" and "label" in df.columns:  # consistency check between attack_cat and label
        mism = int(((df["family"] != "benign").astype(int) != df["label"].astype(int)).sum())
        meta["attack_cat_vs_label_mismatches"] = mism

    drop = set(cfg.get("drop_cols", [])) | set(cfg.get("text_cols_dropped", [])) | {label_col}
    extra = {"family", "day", "file_order", "row_in_file"}
    feats = [c for c in df.columns if c not in drop and c not in extra]

    # string columns
    obj_cols = [c for c in feats if not pd.api.types.is_numeric_dtype(df[c])]
    cat_cfg = cfg.get("categorical_cols", [])
    if cat_cfg != "auto":
        unexpected = sorted(set(obj_cols) - set(cat_cfg))
        if unexpected:
            raise ValueError(f"{name}: unexpected non-numeric feature columns {unexpected}")
    df, cat_map = encode_string_columns(df, obj_cols)
    meta["categorical"] = cat_map
    df[feats] = df[feats].astype(np.float32)

    keep_cols = feats + ["family"] + [c for c in ("day", "file_order", "row_in_file") if c in df.columns]
    df = df[keep_cols]

    df, s1 = inf_to_nan_and_drop(df, feats)
    meta.update(s1)
    meta["rows_after_nan_drop"] = int(len(df))
    df, s2 = dedupe(df, feats)
    meta.update(s2)
    meta["rows_after_dedupe"] = int(len(df))

    df["is_attack"] = (df["family"] != "benign").astype(np.int8)
    df["role"] = assign_roles(df, common["role_fractions"], common["data_seed"])
    df = df.reset_index(drop=True)

    counts = df["family"].value_counts()
    cands = [c for c in cfg["target_candidates"] if c in counts.index]
    if not cands:
        raise ValueError(f"{name}: none of the target candidates {cfg['target_candidates']} survive cleaning")
    target = max(cands, key=lambda c: counts[c])
    meta.update({
        "dataset": name,
        "features": feats,
        "n_features": len(feats),
        "class_counts": {k: int(v) for k, v in counts.items()},
        "role_counts": {k: int(v) for k, v in df["role"].value_counts().items()},
        "target_candidates_counts": {c: int(counts.get(c, 0)) for c in cfg["target_candidates"]},
        "target_family": target,
    })

    if write:
        CLEAN.mkdir(parents=True, exist_ok=True)
        df.to_parquet(CLEAN / f"{name}.parquet", index=False)
        capped = cap_per_role_family(df, common["stream_cap_per_role_family"], common["data_seed"])
        capped.to_parquet(CLEAN / f"{name}_stream.parquet", index=False)
        meta["stream_file_rows"] = int(len(capped))
        with open(CLEAN / f"{name}_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    print_summary(meta)
    return df, meta


def cap_per_role_family(df: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for (_, _), g in df.groupby(["role", "family"], observed=True, sort=True):
        if len(g) > cap:
            g = g.iloc[np.sort(rng.choice(len(g), cap, replace=False))]
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def print_summary(meta: dict) -> None:
    print(f"\n=== {meta['dataset']} ===")
    print(f"raw rows                 : {meta['rows_raw']:,}")
    print(f"rows with +/-inf         : {meta['rows_with_inf']:,}")
    print(f"dropped (NaN/inf)        : {meta['rows_dropped_nan_or_inf']:,}")
    print(f"duplicates removed       : {meta['duplicate_rows_removed']:,}")
    print(f"benign/attack conflicts  : {meta['benign_attack_conflict_rows_removed']:,} rows dropped "
          f"({meta['benign_attack_conflict_vectors']:,} vectors)")
    print(f"attack-family conflicts  : {meta['attack_family_conflict_vectors_majority_relabelled']:,} "
          f"vectors kept under majority family")
    print(f"clean rows               : {meta['rows_after_dedupe']:,}   features: {meta['n_features']}")
    print("classes:")
    for k, v in meta["class_counts"].items():
        print(f"  {k:<28s} {v:>10,}")
    print("roles  :", ", ".join(f"{k}={v:,}" for k, v in meta["role_counts"].items()))
    print("target candidates:", meta["target_candidates_counts"], "-> T =", meta["target_family"], flush=True)


def load_meta(name: str) -> dict:
    with open(CLEAN / f"{name}_meta.json", "r", encoding="utf-8") as f:
        return json.load(f)


def load_stream_table(name: str) -> pd.DataFrame:
    return pd.read_parquet(CLEAN / f"{name}_stream.parquet")


if __name__ == "__main__":
    names = sys.argv[1:] or list(DATASETS)
    common = load_yaml("common")
    for n in names:
        clean_dataset(n, common)
