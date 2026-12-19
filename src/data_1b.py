"""Phase 1b data cleaning (study protocol section 2) for the two fresh datasets.

Usage:  python -m src.data_1b [cse_cic_ids2018 edge_iiotset]

Reuses the Phase 1 steps (inf -> NaN -> drop, de-duplication with label-conflict handling, one role per
distinct vector, per-(role, family) cap for the stream file). What is new:
  * CSE-CIC-IDS2018: chunked reading, repeated header rows and non-numeric rows dropped, columns aligned on
    the features common to every day file, identifiers and timestamps dropped, a uniform random sample per
    class kept while reading (at most 400,000 benign and 150,000 per attack family; bottom-k on a random key).
  * Edge-IIoTset: in every text column "0", "0.0" and "" are mapped to one missing token before anything
    else (the known file-origin leak); identifier and free-text columns dropped; the remaining text columns
    one-hot encoded.
  * T = the attack family with the most train-role rows after cleaning (no candidate list, no human choice).
  * Columns listed in the config under leak_drop_cols (from the leak audit) are dropped before de-duplication.
Outputs go to data/clean/ with the same file names as Phase 1.
"""
from __future__ import annotations

import json
import re
import sys

import numpy as np
import pandas as pd

from .data import (CLEAN, ROOT, assign_roles, cap_per_role_family, dedupe, inf_to_nan_and_drop, load_yaml,
                   normalise_family, print_summary, strip_columns)

DATASETS_1B = ("cse_cic_ids2018", "edge_iiotset")
MISSING = "<missing>"


# ----------------------------------------------------------------------------- CSE-CIC-IDS2018

def _day_from_name(name: str) -> str:
    m = re.search(r"(\d{2})-(\d{2})-(\d{4})", name)
    if not m:
        raise ValueError(f"no date in file name {name}")
    d, mth, y = m.groups()
    return f"{y}-{mth}-{d}"


class BottomK:
    """Uniform random sample without replacement per class, kept while streaming (smallest random keys)."""

    def __init__(self, caps: dict, default_cap: int, rng: np.random.Generator):
        self.caps, self.default_cap, self.rng = caps, default_cap, rng
        self.kept: dict[str, pd.DataFrame] = {}
        self.seen: dict[str, int] = {}

    def add(self, df: pd.DataFrame, cls: pd.Series) -> None:
        df = df.assign(_u=self.rng.random(len(df)))
        for c, g in df.groupby(cls.to_numpy(), sort=False):
            self.seen[c] = self.seen.get(c, 0) + len(g)
            cap = self.caps.get(c, self.default_cap)
            cur = self.kept.get(c)
            g = g if cur is None else pd.concat([cur, g], ignore_index=True)
            if len(g) > cap:
                g = g.nsmallest(cap, "_u")
            self.kept[c] = g

    def result(self) -> pd.DataFrame:
        return pd.concat(self.kept.values(), ignore_index=True).drop(columns="_u")


def read_cse_cic_ids2018(cfg: dict, common: dict) -> tuple[pd.DataFrame, dict]:
    raw_dir = ROOT / cfg["raw_dir"]
    files = sorted(raw_dir.glob("*.csv"), key=lambda p: _day_from_name(p.name))
    if len(files) != cfg["expected_files"]:
        raise FileNotFoundError(f"cse_cic_ids2018: expected {cfg['expected_files']} CSV files in {raw_dir}, "
                                f"found {len(files)}")
    headers = {}
    for p in files:
        headers[p.name] = [c.strip() for c in pd.read_csv(p, nrows=0).columns]
    common_cols = set.intersection(*(set(h) for h in headers.values()))
    drop = set(cfg["drop_cols"]) | {cfg["label_col"]}
    feats = [c for c in headers[files[0].name] if c in common_cols and c not in drop]
    extra_cols = {n: sorted(set(h) - common_cols) for n, h in headers.items() if set(h) - common_cols}

    caps = cfg["sample_caps"]
    rng = np.random.default_rng(common["data_seed"])
    bk = BottomK({"benign": caps["benign"]}, caps["per_attack_family"], rng)
    stats = {"rows_raw": 0, "rows_unparsable_dropped": 0, "repeated_header_rows": 0}
    for order, p in enumerate(files):
        day = _day_from_name(p.name)
        n_file = 0
        for ch in pd.read_csv(p, dtype=str, usecols=lambda c: c.strip() in set(feats) | {cfg["label_col"]},
                              chunksize=cfg["chunk_rows"], keep_default_na=False):
            ch = strip_columns(ch)
            n_file += len(ch)
            lab = ch[cfg["label_col"]].str.strip()
            is_hdr = lab == cfg["label_col"]
            stats["repeated_header_rows"] += int(is_hdr.sum())
            X = ch[feats].apply(pd.to_numeric, errors="coerce").astype(np.float32)
            bad = X.isna().any(axis=1).to_numpy() | is_hdr.to_numpy()   # unparsable or NaN; inf handled later
            stats["rows_unparsable_dropped"] += int(bad.sum())
            X = X.loc[~bad]
            fam = normalise_family(lab.loc[~bad], cfg["benign_labels"])
            X["family"] = fam.to_numpy()
            X["day"] = day
            X["file_order"] = np.int8(order)
            bk.add(X, X["family"])
        stats["rows_raw"] += n_file
        print(f"  read {p.name}: {n_file:,} rows", flush=True)
    df = bk.result()
    stats["rows_seen_per_class"] = {k: int(v) for k, v in sorted(bk.seen.items())}
    stats["sample_caps"] = {"benign": caps["benign"], "per_attack_family": caps["per_attack_family"]}
    stats["rows_kept_per_class_after_caps"] = {k: int(v) for k, v in df["family"].value_counts().items()}
    stats["feature_columns_common_to_all_files"] = len(feats)
    stats["files_with_extra_columns"] = extra_cols
    return df, stats


# ----------------------------------------------------------------------------- Edge-IIoTset

def read_edge_iiotset(cfg: dict, common: dict) -> tuple[pd.DataFrame, dict]:
    path = ROOT / cfg["raw_dir"] / cfg["file"]
    if not path.exists():
        raise FileNotFoundError(f"edge_iiotset: missing {path}")
    header = [c.strip() for c in pd.read_csv(path, nrows=0).columns]
    drop = set(cfg["drop_cols"]) | {cfg["label_col"], cfg["binary_label_col"]}
    keep = [c for c in header if c not in drop]
    frames, n_raw = [], 0
    text_seen: set[str] = set()
    for ch in pd.read_csv(path, dtype=str, keep_default_na=False, chunksize=cfg["chunk_rows"],
                          usecols=lambda c: c.strip() in set(keep) | {cfg["label_col"], cfg["binary_label_col"]}):
        ch = strip_columns(ch)
        n_raw += len(ch)
        out = pd.DataFrame(index=ch.index)
        for c in keep:
            s = ch[c].str.strip()
            num = pd.to_numeric(s, errors="coerce")
            if c in cfg["text_cols"]:
                text_seen.add(c)
                out[c] = s.where(~s.isin(["0", "0.0", ""]), MISSING)   # file-origin leak fix, before anything else
            else:
                out[c] = num.astype(np.float32)
        out["family"] = normalise_family(ch[cfg["label_col"]], cfg["benign_labels"]).to_numpy()
        out["binary"] = ch[cfg["binary_label_col"]].str.strip().to_numpy()
        frames.append(out)
    df = pd.concat(frames, ignore_index=True)
    del frames
    # columns that turned out non-numeric but are not declared text would silently become NaN: refuse
    num_cols = [c for c in keep if c not in cfg["text_cols"]]
    nan_cols = {c: int(df[c].isna().sum()) for c in num_cols if df[c].isna().any()}
    if nan_cols:
        raise ValueError(f"edge_iiotset: numeric columns with unparsable values {nan_cols}; declare them as text")
    lab_mism = int(((df["family"] != "benign").astype(int).astype(str) != df["binary"]).sum())
    df = df.drop(columns="binary")
    onehot = {}
    for c in cfg["text_cols"]:
        cats = sorted(df[c].unique().tolist())
        onehot[c] = cats
        for v in cats:
            df[f"{c}=={v}"] = (df[c] == v).astype(np.float32)
        df = df.drop(columns=c)
    return df, {"rows_raw": n_raw, "one_hot": onehot, "attack_type_vs_attack_label_mismatches": lab_mism}


# ----------------------------------------------------------------------------- pipeline

def clean_dataset_1b(name: str, common: dict | None = None, write: bool = True) -> tuple[pd.DataFrame, dict]:
    common = common or load_yaml("common_1b")
    cfg = load_yaml(name)
    print(f"[{name}] reading", flush=True)
    if name == "cse_cic_ids2018":
        df, meta = read_cse_cic_ids2018(cfg, common)
    elif name == "edge_iiotset":
        df, meta = read_edge_iiotset(cfg, common)
    else:
        raise ValueError(name)

    extra = {"family", "day", "file_order"}
    leak_drop = list(cfg.get("leak_drop_cols") or [])
    feats = [c for c in df.columns if c not in extra and c not in leak_drop]
    meta["leak_drop_cols"] = leak_drop
    df = df[feats + [c for c in ("family", "day", "file_order") if c in df.columns]]
    df[feats] = df[feats].astype(np.float32)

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
    train_counts = df.loc[(df["role"] == "train") & (df["family"] != "benign"), "family"].value_counts()
    target = str(train_counts.index[0])            # most train-role rows (ties: value_counts order, logged)
    meta.update({
        "dataset": name,
        "features": feats,
        "n_features": len(feats),
        "categorical": {},
        "class_counts": {k: int(v) for k, v in counts.items()},
        "role_counts": {k: int(v) for k, v in df["role"].value_counts().items()},
        "train_role_counts_attack": {k: int(v) for k, v in train_counts.items()},
        "target_candidates_counts": {k: int(v) for k, v in train_counts.head(3).items()},
        "target_rule": "attack family with the most train-role rows after cleaning",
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


if __name__ == "__main__":
    common = load_yaml("common_1b")
    for n in sys.argv[1:] or list(DATASETS_1B):
        clean_dataset_1b(n, common)
