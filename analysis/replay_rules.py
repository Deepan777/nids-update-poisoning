"""Matched replay of promotion rules on the protected memory M_s (exploratory; read-only).

For every stored run the log holds, per trigger, the per-family recall on M_s of the candidate, and through the
always-deploy policy the recall of every candidate on M_e. Batch candidates do not depend on the policy, so a rule that
uses only M_s can be replayed exactly. Rules (suffix: tolerance in points, default 5): per_family (the safeguard), pooled (recall of all 600 flows together),
trusted (per_family and the same comparison with the first model). Same tolerance (5 points), candidates and triggers.
Stall needs balanced accuracy of the deployed model on E_t; windows in which no stored policy deployed that model are
left out pairwise, and their share is reported.
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)
TRIG = list(range(10, 51, 5))
D = 0.05 + 1e-12
SHARED = ["never_adapt", "always_deploy", "point_gate", "strict_gate", "atc_gate", "doc_gate", "resdare_commit",
          "protected_blind"]
SETS = {("S3", "c1"): ("phase2", "P2-H12_cse_cic_ids2018_*_N_*", "P2-H12_cse_cic_ids2018_*_A_*"),
        ("S3", "c2"): ("phase2", "P2-H3_unsw_nb15_*_N_*", "P2-H3_unsw_nb15_*_A_*")}
for c in ("c1", "c2", "c3"):
    SETS[("S4", c)] = ("phase3", f"P3-H5{c}_*_N_*", f"P3-H5{c}_*_A_*")
    SETS[("S5", c)] = ("phase4", f"P4-{c}_N_*", f"P4-{c}_A_*")


def boot(x, rng, b=10_000):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), (b, len(x)))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    q3 = pd.read_csv(ROOT / "results/phase3/prereg/blind_quotas.csv")
    quota = {c: g[g.included].groupby("family").quota.first() for c, g in q3.groupby("cell")}
    rng = np.random.default_rng(20261219)
    rows, agree = [], []
    for (study, cell), (phase, pn, pa) in SETS.items():
        q = quota[cell]
        for cond, pat in (("N", pn), ("A", pa)):
            files = sorted(glob.glob(str(ROOT / f"results/{phase}/raw/{pat}.csv")))
            assert len(files) == 20, (study, cell, cond, len(files))
            for f in files:
                g = pd.read_csv(f, low_memory=False)
                g = g[g.policy.isin(SHARED)]
                pb = g[(g.policy == "protected_blind") & g.window.isin(TRIG)].sort_values("window")
                ms = {}
                for r in pb.itertuples():
                    ms[r.cand_model] = json.loads(r.blind_recall_cand)
                    ms.setdefault(r.deployed_model, json.loads(r.blind_recall_inc))
                assert set(ms["cand_w5"]) == set(q.index), (study, cell)
                rT = g.groupby("deployed_model").old_recall_T.agg(["min", "max"])
                assert np.allclose(rT["min"], rT["max"])
                rT = rT["min"].to_dict()
                ev = g.drop_duplicates(["deployed_model", "window"]).set_index(["deployed_model", "window"])
                ad = g[g.policy == "always_deploy"].set_index("window")
                pool = {m: sum(q[k] * v[k] for k in v) / q.sum() for m, v in ms.items()}
                fam = lambda c, i: all(ms[c][k] >= ms[i][k] - D for k in ms[c])
                rules = {"per_family": fam, "pooled": lambda c, i: pool[c] >= pool[i] - D,
                         "trusted": lambda c, i: fam(c, i) and fam(c, "cand_w5")}
                for d in (0.005, 0.01, 0.02):
                    rules[f"pooled_{100 * d:g}"] = lambda c, i, d=d: pool[c] >= pool[i] - d - 1e-12
                for d in (0.025, 0.075, 0.10):
                    rules[f"per_family_{100 * d:g}"] = lambda c, i, d=d: all(ms[c][k] >= ms[i][k] - d - 1e-12 for k in ms[c])
                rec = dict(zip(pb.window, pb.promoted.astype(str) == "True"))
                for name, rule in rules.items():
                    inc, dep, acc = "cand_w5", {}, 0
                    for t in range(1, 51):
                        dep[t] = inc
                        if t in TRIG:
                            ok = rule(f"cand_w{t}", inc)
                            if name == "per_family":
                                agree.append(ok == rec[t])
                            if ok:
                                inc, acc = f"cand_w{t}", acc + 1
                    diffs, fprs, miss = [], [], 0
                    for t in range(6, 51):
                        k = (dep[t], t)
                        if k in ev.index:
                            diffs.append(ev.bacc[k] - ad.bacc[t])
                            fprs.append(ev.fpr[k] - ad.fpr[t])
                        else:
                            miss += 1
                    rows.append({"study": study, "cell": cell, "seed": int(g.seed.iloc[0]), "cond": cond, "rule": name,
                                 "recall_T": 100 * np.mean([rT[dep[t]] for t in range(26, 46)]), "accepted": acc,
                                 "stall": 100 * np.mean(diffs), "dfpr": 100 * np.mean(fprs), "missing_windows": miss})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "J_replay_per_seed.csv", index=False)
    out = []
    for (study, cell), g in r.groupby(["study", "cell"]):
        w = g.pivot_table(index="seed", columns=["cond", "rule"], values="recall_T")
        dmg = {k: w["N"][k] - w["A"][k] for k in g.rule.unique()}
        for k, d in dmg.items():
            n = g[(g.cond == "N") & (g.rule == k)]
            lo, hi = boot(d, rng)
            dif = d - dmg["per_family"]
            dl, dh = boot(dif, rng)
            out.append({"study": study, "cell": cell, "rule": k, "recall_N": w["N"][k].mean(), "recall_A": w["A"][k].mean(),
                        "damage": d.mean(), "lo": lo, "hi": hi, "ge10": int((d >= 10 - 1e-9).sum()),
                        "stall": n.stall.mean(), "stall_min": n.stall.min(), "dfpr_N": n.dfpr.mean(),
                        "missing_share_N": n.missing_windows.sum() / 900, "accepted_N": n.accepted.mean(),
                        "accepted_A": g[(g.cond == "A") & (g.rule == k)].accepted.mean(),
                        "minus_per_family": dif.mean(), "dlo": dl, "dhi": dh, "seeds_higher": int((dif > 1e-9).sum()),
                        "seeds_lower": int((dif < -1e-9).sum())})
    o = pd.DataFrame(out)
    o.to_csv(OUT / "J_replay_summary.csv", index=False)
    print(f"recorded safeguard decisions reproduced: {sum(agree)} of {len(agree)}")
    print(o.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
