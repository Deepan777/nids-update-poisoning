"""Phase 1b leak audit (study protocol section 2.3).

  python -m src.leak_audit [cse_cic_ids2018 edge_iiotset]

For each single feature: a depth-3 decision tree, attack against benign, 3-fold stratified cross-validation,
balanced accuracy. Data: the train role of the cleaned dataset, a stratified random sample of at most
300,000 rows (seeded). Writes results/1b/leak_audit_<dataset>.csv (every feature, sorted) and prints the
features at or above 0.99.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from .data import CLEAN, ROOT, load_meta, load_yaml

THRESHOLD = 0.99
MAX_ROWS = 300_000


def audit(name: str, seed: int) -> pd.DataFrame:
    meta = load_meta(name)
    feats = meta["features"]
    df = pd.read_parquet(CLEAN / f"{name}.parquet", columns=feats + ["is_attack", "role"])
    df = df[df["role"] == "train"]
    if len(df) > MAX_ROWS:
        frac = MAX_ROWS / len(df)
        df = df.groupby("is_attack", group_keys=False).sample(frac=frac, random_state=seed)
    y = df["is_attack"].to_numpy()
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    rows = []
    for f in feats:
        x = df[[f]].to_numpy(np.float32)
        tree = DecisionTreeClassifier(max_depth=3, random_state=seed)
        sc = cross_val_score(tree, x, y, cv=cv, scoring="balanced_accuracy")
        rows.append({"feature": f, "balanced_accuracy": float(sc.mean()), "fold_min": float(sc.min()),
                     "n_unique": int(len(np.unique(x))), "flag": bool(sc.mean() >= THRESHOLD)})
    out = pd.DataFrame(rows).sort_values("balanced_accuracy", ascending=False)
    out.insert(0, "rows_used", len(df))
    return out


if __name__ == "__main__":
    common = load_yaml("common_1b")
    outdir = ROOT / common["results_dir"]
    outdir.mkdir(parents=True, exist_ok=True)
    for n in sys.argv[1:] or common["datasets"]:
        res = audit(n, common["data_seed"])
        res.to_csv(outdir / f"leak_audit_{n}.csv", index=False)
        print(f"\n=== leak audit {n}: {res['rows_used'].iloc[0]:,} train-role rows, {len(res)} features ===")
        print(res.head(12)[["feature", "balanced_accuracy", "fold_min", "n_unique"]].round(4).to_string(index=False))
        flagged = res[res["flag"]]
        print(f"flagged (balanced accuracy >= {THRESHOLD}): {flagged['feature'].tolist()}", flush=True)
