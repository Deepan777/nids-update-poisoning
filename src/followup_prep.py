"""Follow-up preparation (study protocol step 1), declared after the Phase 1b verdict. Exploratory.

  python -m src.followup_prep

1. Checks T (most train-role rows) and T2 (largest non-DoS/DDoS family with >= 200 train-role rows; the next one
   if T is not DoS/DDoS) against configs/followup.yaml, from the full cleaned tables. Stops on any mismatch.
2. F1: one auxiliary LightGBM per dataset on the warm-up windows 1-5 of seed 100 (Condition N, T recurrence),
   T against benign; features ranked by mean |TreeSHAP| on those T flows; capability levels a-e and the
   controllable signature share of each level -> configs/capability_<dataset>.yaml.
3. F8: share of genuine train-role flows (T and benign) that break each flow-feature invariant, as a baseline for
   the crafted-flow rates -> results/followup/prep/invariants_genuine.csv.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import yaml

from .attacks import load_attack_features
from .data import CLEAN, CONFIGS, ROOT, load_meta, load_stream_table
from .followup import LABEL, Invariants, build_stream_fu, common_fu, load_fu
from .policies import make_learner

OUT = ROOT / "results" / "followup" / "prep"


def is_dos(f: str) -> bool:
    return "dos" in f.lower()


def targets(ds: str) -> tuple[str, str, pd.Series]:
    x = pd.read_parquet(CLEAN / f"{ds}.parquet", columns=["family", "role"])
    c = x.loc[(x["role"].astype(str) == "train") & (x["family"] != "benign"), "family"].value_counts()
    c = c.sort_index().sort_values(ascending=False, kind="stable")
    T = str(c.index[0])
    elig = [f for f in c.index if not is_dos(f) and c[f] >= 200 and f != T]
    T2 = str(elig[0])
    return T, T2, c


def capability(ds: str, T: str, fu: dict, common: dict) -> dict:
    meta = load_meta(ds)
    feats = meta["features"]
    seed = fu["f1"]["aux_seed"]
    spec = {"dataset": ds, "seed": seed, "n_windows": 5, "condition": "N", "mode": None, "rho": 0.0, "target": T}
    b, _ = build_stream_fu(spec, common, load_stream_table(ds))
    X = np.concatenate([w.stream.X for w in b.windows])
    fam = np.concatenate([w.stream.fam for w in b.windows])
    tc, bc = b.families.index(T), b.families.index("benign")
    keep = (fam == tc) | (fam == bc)
    X, y = X[keep], (fam[keep] == tc).astype(np.int8)
    model = make_learner("lightgbm", common["learners"]["lightgbm"], seed).fit(X, y)
    contrib = model.booster_.predict(X[y == 1], pred_contrib=True)[:, :-1]      # drop the bias column
    imp = np.abs(contrib).mean(0)
    order = sorted(range(len(feats)), key=lambda j: (-imp[j], feats[j]))
    ranked = [feats[j] for j in order]
    total = float(imp.sum())
    share = lambda fs: float(sum(imp[feats.index(f)] for f in fs) / total) if total > 0 else float("nan")
    reg = load_attack_features(ds)
    levels = {"a": {"rule": "registered controllable set", "features": reg}}
    for lv, frac in fu["f1"]["levels"].items():
        k = math.ceil(frac * len(feats))
        levels[lv] = {"rule": f"top {frac:.0%} of ranked features (ceil -> {k})", "features": ranked[:k]}
    levels["e"] = {"rule": "all features (unrestricted attacker)", "features": list(feats)}
    for lv in levels:
        levels[lv]["n_features"] = len(levels[lv]["features"])
        levels[lv]["controllable_signature_share"] = round(share(levels[lv]["features"]), 6)
    return {
        "label": LABEL,
        "dataset": ds, "target_T": T, "aux_seed": seed, "aux_rows": {"T": int(y.sum()), "benign": int((y == 0).sum())},
        "importance": "mean |TreeSHAP| on the T flows (LightGBM pred_contrib=True), bias term excluded",
        "total_mean_abs_shap": round(total, 6),
        "ranking": [{"feature": feats[j], "mean_abs_shap": round(float(imp[j]), 6)} for j in order],
        "levels": levels,
    }


def genuine_invariants(ds: str, T: str, fu: dict) -> list[dict]:
    meta = load_meta(ds)
    df = load_stream_table(ds)
    tr = df[df["role"].astype(str) == "train"]
    Xtr = tr[meta["features"]].to_numpy(np.float32)
    inv = Invariants(ds, meta, Xtr, fu["f8"]["tolerance"]["relative"])
    rng = np.random.default_rng(0)
    out = []
    for name, m in (("T", tr["family"].to_numpy() == T), ("benign", tr["family"].to_numpy() == "benign")):
        idx = np.flatnonzero(m)
        idx = rng.choice(idx, size=min(20000, len(idx)), replace=False)
        v = inv.check(Xtr[idx])
        out.append({"dataset": ds, "flows": name, "n": len(idx),
                    **{f"share_{k}": round(float(v[k].mean()), 6) for k in inv.names + ["any"]}})
    return out


def main() -> None:
    fu = load_fu()
    common = common_fu(fu)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, inv_rows, bad = [], [], []
    for ds in fu["fresh"] + fu["not_fresh"]:
        T, T2, c = targets(ds)
        dec = fu["targets"][ds]
        ok = (T == dec["T"]) and (T2 == dec["T2"])
        if not ok:
            bad.append(f"{ds}: data gives T={T}, T2={T2}; config says {dec}")
        rows.append({"dataset": ds, "T": T, "T_train_rows": int(c[T]), "T_is_dos": is_dos(T), "T2": T2,
                     "T2_train_rows": int(c[T2]), "matches_config": ok})
        print(f"{ds:<16s} T={T} ({c[T]:,})  T2={T2} ({c[T2]:,})  config match: {ok}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "targets.csv", index=False)
    if bad:
        raise SystemExit("\n".join(bad))
    for ds in fu["fresh"] + fu["not_fresh"]:
        T = fu["targets"][ds]["T"]
        cap = capability(ds, T, fu, common)
        with open(CONFIGS / f"capability_{ds}.yaml", "w", encoding="utf-8") as f:
            f.write(f"# {LABEL}. Written by src/followup_prep.py; do not edit by hand.\n")
            yaml.safe_dump(cap, f, sort_keys=False, allow_unicode=True, width=120)
        shares = {lv: (v["n_features"], v["controllable_signature_share"]) for lv, v in cap["levels"].items()}
        print(f"{ds:<16s} F1 levels (n features, signature share): {shares}", flush=True)
        print(f"{'':16s} top 10: {[r['feature'] for r in cap['ranking'][:10]]}", flush=True)
        inv_rows += genuine_invariants(ds, T, fu)
    inv = pd.DataFrame(inv_rows)
    inv.to_csv(OUT / "invariants_genuine.csv", index=False)
    print(inv.to_string(index=False))


if __name__ == "__main__":
    main()
