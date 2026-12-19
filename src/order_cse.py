"""Follow-up F6 helper: recover the within-day row order of the cleaned CSE-CIC-IDS2018 sample.

The registered cleaning (src/data_1b.py) keeps the day of every row but not its position within the day file,
because the per-class bottom-k sample reorders rows. This script re-runs exactly the same seeded sampler
(same files, chunking, parsing and random keys) with one extra column, the row's position in its file,
then maps every row of the registered clean table to that position through its feature-vector hash.

It never writes to the registered files. Output: data/clean/cse_cic_ids2018_order.parquet with columns
vec_hash, file_order, row_in_file. It refuses to write if any clean row is unmatched.

  python -m src.order_cse
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import CLEAN, ROOT, hash_vectors, load_meta, load_yaml, normalise_family, strip_columns
from .data_1b import BottomK, _day_from_name


def main() -> None:
    cfg = load_yaml("cse_cic_ids2018")
    common = load_yaml("common")       # data_seed is the same in common.yaml and common_1b.yaml
    meta = load_meta("cse_cic_ids2018")
    feats = meta["features"]
    raw_dir = ROOT / cfg["raw_dir"]
    files = sorted(raw_dir.glob("*.csv"), key=lambda p: _day_from_name(p.name))
    caps = cfg["sample_caps"]
    rng = np.random.default_rng(common["data_seed"])
    bk = BottomK({"benign": caps["benign"]}, caps["per_attack_family"], rng)
    for order, p in enumerate(files):
        pos = 0
        for ch in pd.read_csv(p, dtype=str, usecols=lambda c: c.strip() in set(feats) | {cfg["label_col"]},
                              chunksize=cfg["chunk_rows"], keep_default_na=False):
            ch = strip_columns(ch)
            rif = np.arange(pos, pos + len(ch), dtype=np.int32)
            pos += len(ch)
            lab = ch[cfg["label_col"]].str.strip()
            is_hdr = lab == cfg["label_col"]
            X = ch[feats].apply(pd.to_numeric, errors="coerce").astype(np.float32)
            bad = X.isna().any(axis=1).to_numpy() | is_hdr.to_numpy()
            X = X.loc[~bad]
            fam = normalise_family(lab.loc[~bad], cfg["benign_labels"])
            X["family"] = fam.to_numpy()
            X["day"] = _day_from_name(p.name)
            X["file_order"] = np.int8(order)
            X["row_in_file"] = rif[~bad]
            bk.add(X, X["family"])
        print(f"  {p.name}: {pos:,} rows", flush=True)
    df = bk.result()
    Xf = df[feats].replace([np.inf, -np.inf], np.nan)
    df = df.loc[~Xf.isna().any(axis=1)]
    h = hash_vectors(df[feats])
    first = pd.DataFrame({"vec_hash": h, "file_order": df["file_order"].to_numpy(),
                          "row_in_file": df["row_in_file"].to_numpy()}).drop_duplicates("vec_hash", keep="first")
    clean = pd.read_parquet(CLEAN / "cse_cic_ids2018.parquet", columns=["vec_hash", "file_order", "day"])
    m = clean.merge(first, on="vec_hash", how="left", suffixes=("", "_rec"))
    unmatched = int(m["row_in_file"].isna().sum())
    day_mismatch = int((m["file_order"] != m["file_order_rec"]).sum())
    print(f"clean rows {len(clean):,}  unmatched {unmatched}  file mismatches {day_mismatch}", flush=True)
    if unmatched or day_mismatch:
        raise SystemExit("recovery failed: not writing the order file")
    m[["vec_hash", "file_order", "row_in_file"]].to_parquet(CLEAN / "cse_cic_ids2018_order.parquet", index=False)
    print("wrote data/clean/cse_cic_ids2018_order.parquet", flush=True)


if __name__ == "__main__":
    main()
