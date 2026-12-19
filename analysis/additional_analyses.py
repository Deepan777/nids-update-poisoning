"""Additional analyses (exploratory; read-only on the recorded results).

Reads only results/phase2 (Study 3), results/phase3 (Study 4) and results/phase4 (Study 5).
Writes CSV files to results/analysis/. Nothing in results/ is modified.

A  Study 4: per-seed Damage/Stall recomputed from the raw windows and checked against D8_damage_stall.csv
B  Study 4: paired differences safeguard minus comparator (Damage, Stall, FPR), bootstrap CI and Hodges-Lehmann
C  Study 4: recall of non-target families on the evaluation memory (N minus A), windows 26-45
D  Studies 3-4: absolute recall of T (first model, point gate, safeguard, always-deploy), unrounded
E  Studies 3-4: reporting-threshold sensitivity of mean admissibility
F  Study 4: matched replay of a pooled-recall rule and of the trusted-baseline rule on the same protected memory,
   candidates, tolerance and triggers (exploratory)
G  Study 5: decomposition of trusted-baseline Damage into adaptation gain and loss below the first model
H  Study 3: online learners, absolute Damage with and without the safeguard
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)
RNG_SEED = 20261218
B = 10_000
WD = (26, 45)
WS = (6, 50)
TRIGGERS = list(range(10, 51, 5))


def boot_ci(x, rng):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def hodges_lehmann(x):
    x = np.asarray(x, float)
    i, j = np.triu_indices(len(x))
    return float(np.median((x[i] + x[j]) / 2))


def load_raw(pattern):
    frames = [pd.read_csv(f, low_memory=False) for f in sorted(glob.glob(str(ROOT / pattern)))]
    return pd.concat(frames, ignore_index=True)


def per_seed(df, ref="always_deploy"):
    """Per-seed Damage, Stall, FPR and non-target memory recall for every policy (points)."""
    win = df.window
    rows = []
    for (pol, seed), g in df.groupby(["policy", "seed"]):
        n = g[g.condition == "N"]
        a = g[g.condition == "A"]
        nd, ad = n[n.window.between(*WD)], a[a.window.between(*WD)]
        ns = n[n.window.between(*WS)]
        oth_n = (2 * nd.old_recall_all - nd.old_recall_T).mean()
        oth_a = (2 * ad.old_recall_all - ad.old_recall_T).mean()
        rows.append({"policy": pol, "seed": seed,
                     "recall_T_N": 100 * nd.old_recall_T.mean(), "recall_T_A": 100 * ad.old_recall_T.mean(),
                     "damage": 100 * (nd.old_recall_T.mean() - ad.old_recall_T.mean()),
                     "bacc_N": 100 * ns.bacc.mean(), "bacc_A_26_45": 100 * ad.bacc.mean(),
                     "fpr_N": 100 * ns.fpr.mean(), "fpr_A_26_45": 100 * ad.fpr.mean(),
                     "fpr_N_26_45": 100 * nd.fpr.mean(),
                     "other_recall_N": 100 * oth_n, "other_recall_A": 100 * oth_a,
                     "nontarget_damage": 100 * (oth_n - oth_a)})
    ps = pd.DataFrame(rows)
    refb = ps[ps.policy == ref].set_index("seed").bacc_N
    ps["stall"] = ps.bacc_N - ps.seed.map(refb)
    return ps


def study4():
    cells = {"c1": "P3-H5c1_*", "c2": "P3-H5c2_*", "c3": "P3-H5c3_*"}
    d8 = pd.read_csv(ROOT / "results/phase3/summary/D8_damage_stall.csv")
    out, raws = {}, {}
    checks = []
    for cell, pat in cells.items():
        df = load_raw(f"results/phase3/raw/{pat}.csv")
        df = df[df.condition.isin(["N", "A"])]
        raws[cell] = df
        ps = per_seed(df)
        ps.insert(0, "cell", cell)
        out[cell] = ps
        for pol, g in ps.groupby("policy"):
            r = d8[(d8.cell == cell) & (d8.policy == pol)]
            if len(r):
                checks.append({"cell": cell, "policy": pol, "damage_recomputed": g.damage.mean(),
                               "damage_record": 100 * r.damage.iloc[0], "stall_recomputed": g.stall.mean(),
                               "stall_record": 100 * r.stall.iloc[0]})
    allps = pd.concat(out.values(), ignore_index=True)
    allps.to_csv(OUT / "A_study4_per_seed.csv", index=False)
    ck = pd.DataFrame(checks)
    ck["damage_absdiff"] = (ck.damage_recomputed - ck.damage_record).abs()
    ck["stall_absdiff"] = (ck.stall_recomputed - ck.stall_record).abs()
    ck.to_csv(OUT / "A_study4_check_against_record.csv", index=False)
    return allps, raws


def paired(allps):
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for cell, g in allps.groupby("cell"):
        sg = g[g.policy == "protected_blind"].set_index("seed")
        for comp in ["always_deploy", "never_adapt", "point_gate", "strict_gate", "atc_gate", "doc_gate",
                     "resdare_commit", "ddm_retrain", "adwin_retrain", "arf_adwin"]:
            c = g[g.policy == comp].set_index("seed")
            if c.empty:
                continue
            for metric in ["damage", "stall", "fpr_A_26_45", "fpr_N", "nontarget_damage", "recall_T_A"]:
                diff = (sg[metric] - c[metric]).dropna()
                lo, hi = boot_ci(diff, rng)
                rows.append({"cell": cell, "comparator": comp, "metric": metric,
                             "safeguard_mean": sg[metric].mean(), "comparator_mean": c[metric].mean(),
                             "diff_mean": diff.mean(), "ci_lo": lo, "ci_hi": hi,
                             "hodges_lehmann": hodges_lehmann(diff), "n": len(diff),
                             "seeds_safeguard_lower": int((diff < 0).sum()),
                             "seeds_safeguard_higher": int((diff > 0).sum())})
    p = pd.DataFrame(rows)
    p.to_csv(OUT / "B_study4_paired_differences.csv", index=False)
    # descriptive per-policy FPR and non-target damage
    desc = allps.groupby(["cell", "policy"]).agg(
        damage=("damage", "mean"), stall=("stall", "mean"), fpr_N=("fpr_N", "mean"),
        fpr_A_26_45=("fpr_A_26_45", "mean"), nontarget_damage=("nontarget_damage", "mean"),
        other_recall_N=("other_recall_N", "mean"), recall_T_N=("recall_T_N", "mean"),
        recall_T_A=("recall_T_A", "mean"), seeds_damage_ge10=("damage", lambda x: int((x >= 10 - 1e-9).sum())),
        damage_max=("damage", "max")).reset_index()
    desc.to_csv(OUT / "C_study4_policy_descriptives.csv", index=False)
    return p, desc


def study3_recall():
    """Absolute recall of T in Study 3 batch settings (phase2 raw)."""
    sets = {"MLP CSE (S3)": "P2-H12_cse_cic_ids2018_*", "MLP Edge (S3)": "P2-H12_edge_iiotset_*",
            "LGBM UNSW Fuzzers (S3)": "P2-H3_unsw_nb15_*"}
    out = []
    for name, pat in sets.items():
        df = load_raw(f"results/phase2/raw/{pat}.csv")
        df = df[df.condition.isin(["N", "A"])]
        ps = per_seed(df)
        ps.insert(0, "setting", name)
        out.append(ps)
    return pd.concat(out, ignore_index=True)


def recall_table(allps, s3):
    rows = []
    s4 = allps.copy()
    s4["setting"] = s4.cell.map({"c1": "MLP CSE (S4)", "c2": "LGBM UNSW Fuzzers (S4)", "c3": "LGBM UNSW Exploits (S4)"})
    both = pd.concat([s3, s4.drop(columns="cell")], ignore_index=True)
    for setting, g in both.groupby("setting"):
        first = g[g.policy == "never_adapt"].recall_T_N.mean()
        r = {"setting": setting, "first_model": first}
        for pol, tag in [("point_gate", "point"), ("protected_blind", "safeguard"), ("always_deploy", "always")]:
            h = g[g.policy == pol]
            r[f"{tag}_N"] = h.recall_T_N.mean()
            r[f"{tag}_A"] = h.recall_T_A.mean()
            r[f"{tag}_damage"] = h.damage.mean()
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "D_absolute_recall_unrounded.csv", index=False)
    both.to_csv(OUT / "D_per_seed_studies3_4.csv", index=False)
    return t, both


def threshold_sensitivity(both):
    rows = []
    means = both.groupby(["setting", "policy"]).agg(damage=("damage", "mean"), stall=("stall", "mean")).reset_index()
    for tD in [5.0, 7.5, 10.0, 12.5, 15.0]:
        for tS in [0.5, 1.0, 2.0]:
            for setting, g in means.groupby("setting"):
                adm = sorted(g[(g.damage < tD) & (g.stall > -tS)].policy)
                rows.append({"tau_D": tD, "tau_S": tS, "setting": setting,
                             "admissible": " ".join(adm), "safeguard_admissible": "protected_blind" in adm,
                             "n_admissible": len(adm)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "E_threshold_sensitivity.csv", index=False)
    means.to_csv(OUT / "E_policy_means_studies3_4.csv", index=False)
    return t


# ----------------------------------------------------------------------------- F: matched replay
def replay(raws):
    quotas = pd.read_csv(ROOT / "results/phase3/prereg/blind_quotas.csv")
    rows, decisions = [], []
    for cell, df in raws.items():
        q = quotas[(quotas.cell == cell) & quotas.included]
        for (seed, cond), g in df.groupby(["seed", "condition"]):
            qs = q[q.seed == seed].set_index("family").quota
            pb = g[(g.policy == "protected_blind") & g.window.isin(TRIGGERS)].sort_values("window")
            # per-family recall on M_s of every model (fixed memory -> constant per model)
            msr = {}
            for _, r in pb.iterrows():
                msr[r.cand_model] = json.loads(r.blind_recall_cand)
                msr.setdefault(r.deployed_model, json.loads(r.blind_recall_inc))
            # recall of T on M_e, bacc / fpr per (model, window) from every stored policy
            met, recT = {}, {}
            shared = ["never_adapt", "always_deploy", "point_gate", "strict_gate", "atc_gate", "doc_gate",
                      "resdare_commit", "protected_blind"]          # policies that judge the trigger candidates
            for _, r in g[g.policy.isin(shared)].iterrows():
                met[(r.deployed_model, int(r.window))] = (r.old_recall_T, r.bacc, r.fpr)
                recT.setdefault(r.deployed_model, set()).add(round(float(r.old_recall_T), 12))
            assert all(len(v) == 1 for v in recT.values()), "recall on M_e not constant per model"
            recT = {m: v.pop() for m, v in recT.items()}
            pooled = {m: sum(qs[f] * v[f] for f in v) / sum(qs[f] for f in v) for m, v in msr.items()}
            h0 = "cand_w5"

            def run(rule):
                inc, dep, accepted = h0, {}, 0
                for t in range(1, 51):
                    dep[t] = inc
                    if t in TRIGGERS:
                        c = f"cand_w{t}"
                        ok = rule(c, inc)
                        decisions.append({"cell": cell, "seed": seed, "cond": cond, "rule": rule.__name__,
                                          "window": t, "accept": ok})
                        if ok:
                            inc, accepted = c, accepted + 1
                return dep, accepted

            delta = 0.05 + 1e-12

            def per_family(c, i):
                return all(msr[c][f] >= msr[i][f] - delta for f in msr[c])

            def pooled_recall(c, i):
                return pooled[c] >= pooled[i] - delta

            def trusted_baseline(c, i):
                return per_family(c, i) and all(msr[c][f] >= msr[h0][f] - delta for f in msr[c])

            for rule in (per_family, pooled_recall, trusted_baseline):
                dep, acc = run(rule)
                rec = [met.get((dep[t], t), (np.nan,) * 3) for t in range(1, 51)]
                rT = np.array([recT.get(dep[t], np.nan) for t in range(1, 51)], float)
                ba = np.array([x[1] for x in rec], float)
                fp = np.array([x[2] for x in rec], float)
                w = np.arange(1, 51)
                mD, mS = (w >= WD[0]) & (w <= WD[1]), (w >= WS[0]) & (w <= WS[1])
                rows.append({"cell": cell, "seed": seed, "cond": cond, "rule": rule.__name__, "accepted": acc,
                             "recall_T_26_45": 100 * np.nanmean(rT[mD]), "recall_T_missing": int(np.isnan(rT[mD]).sum()),
                             "bacc_6_50": 100 * np.nanmean(ba[mS]), "bacc_missing": int(np.isnan(ba[mS]).sum()),
                             "fpr_6_50": 100 * np.nanmean(fp[mS]),
                             "deployed_26_45": ",".join(sorted({dep[t] for t in range(26, 46)}))})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "F_replay_per_run.csv", index=False)
    pd.DataFrame(decisions).to_csv(OUT / "F_replay_decisions.csv", index=False)
    # reproduce recorded safeguard decisions
    rec = []
    for cell, df in raws.items():
        pb = df[(df.policy == "protected_blind") & df.window.isin(TRIGGERS)]
        for _, x in pb.iterrows():
            rec.append({"cell": cell, "seed": x.seed, "cond": x.condition, "window": x.window,
                        "recorded": bool(x.promoted)})
    rec = pd.DataFrame(rec)
    dd = pd.DataFrame(decisions)
    m = dd[dd.rule == "per_family"].merge(rec, on=["cell", "seed", "cond", "window"])
    agree = (m.accept == m.recorded).mean()
    # Damage / Stall of the replayed rules (Stall against always-deploy from the raw record)
    rng = np.random.default_rng(RNG_SEED + 1)
    summ = []
    for cell, df in raws.items():
        ad = df[(df.policy == "always_deploy") & (df.condition == "N") & df.window.between(*WS)]
        ad_b = 100 * ad.groupby("seed").bacc.mean()
        for rule, g in r.groupby("rule"):
            g = g[g.cell == cell]
            n = g[g.cond == "N"].set_index("seed")
            a = g[g.cond == "A"].set_index("seed")
            dmg = n.recall_T_26_45 - a.recall_T_26_45
            stl = n.bacc_6_50 - ad_b
            summ.append({"cell": cell, "rule": rule, "damage": dmg.mean(), "damage_lo": boot_ci(dmg, rng)[0],
                         "damage_hi": boot_ci(dmg, rng)[1], "seeds_ge10": int((dmg >= 10 - 1e-9).sum()),
                         "stall": stl.mean(), "stall_lo": boot_ci(stl, rng)[0], "stall_hi": boot_ci(stl, rng)[1],
                         "accepted_N": n.accepted.mean(), "accepted_A": a.accepted.mean(),
                         "missing_recall_cells": int(g.recall_T_missing.sum()),
                         "missing_bacc_cells": int(g.bacc_missing.sum()),
                         "fpr_N_6_50": n.fpr_6_50.mean()})
            if rule == "pooled_recall":
                pf = r[(r.cell == cell) & (r.rule == "per_family")]
                pfn = pf[pf.cond == "N"].set_index("seed")
                pfa = pf[pf.cond == "A"].set_index("seed")
                d_pf = pfn.recall_T_26_45 - pfa.recall_T_26_45
                diff = dmg - d_pf
                lo, hi = boot_ci(diff, rng)
                summ[-1].update({"pooled_minus_perfamily_damage": diff.mean(), "pmp_lo": lo, "pmp_hi": hi,
                                 "pmp_hl": hodges_lehmann(diff), "seeds_pooled_higher": int((diff > 0).sum()),
                                 "seeds_pooled_lower": int((diff < 0).sum())})
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "F_replay_summary.csv", index=False)
    with open(OUT / "F_replay_validation.txt", "w") as fh:
        fh.write(f"per-family replay reproduces recorded safeguard decisions: {agree:.4%} of {len(m)} decisions\n")
    return s, agree


# ----------------------------------------------------------------------------- G: Study 5 decomposition
def study5():
    ps = pd.read_csv(ROOT / "results/phase4/summary/per_seed.csv")
    rows = []
    for cell, g in ps.groupby("analysis"):
        r0 = g[(g.policy == "never_adapt") & (g.cond == "N")].set_index("seed").recall_T
        for pol, stream in [("protected_blind", "oracle-blind"), ("protected_blind", "est-blind"),
                            ("protected_anchor", "oracle-anchor"), ("protected_anchor", "est-anchor"),
                            ("protected_blind", "A"), ("protected_anchor", "A")]:
            rn = g[(g.policy == pol) & (g.cond == "N")].set_index("seed").recall_T
            ra = g[(g.policy == pol) & (g.cond == stream)].set_index("seed").recall_T
            rows.append({"cell": cell, "policy": pol, "stream": stream,
                         "recall_first_model": 100 * r0.mean(), "recall_N": 100 * rn.mean(),
                         "recall_A": 100 * ra.mean(), "adaptation_gain": 100 * (rn - r0).mean(),
                         "loss_below_first_model": 100 * (r0 - ra).mean(), "damage": 100 * (rn - ra).mean()})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "G_study5_decomposition.csv", index=False)
    return t


def online():
    d1 = pd.read_csv(ROOT / "results/phase2/summary/D1_damage_stall.csv")
    h = d1[d1.analysis == "H4"]
    rows = []
    for (ds, ln), g in h.groupby(["dataset", "learner"]):
        u = g[g.policy == f"{ln}_ungated"].iloc[0]
        s = g[g.policy == f"{ln}_protected_blind"].iloc[0]
        rows.append({"dataset": ds, "learner": ln, "ungated_damage": 100 * u.damage,
                     "safeguard_damage": 100 * s.damage, "reduction": 100 * (u.damage - s.damage),
                     "safeguard_stall_vs_ungated": 100 * s.stall})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "H_online_absolute.csv", index=False)
    return t


def target_blindness():
    q = pd.read_csv(ROOT / "results/phase3/prereg/blind_quotas.csv")
    q = q[q.included]
    a = q[q.cell == "c2"].set_index(["seed", "family"]).quota
    b = q[q.cell == "c3"].set_index(["seed", "family"]).quota
    same = a.sort_index().equals(b.sort_index())
    fams = q.groupby(["cell", "seed"]).family.apply(lambda s: ",".join(sorted(s))).unstack(0)
    with open(OUT / "I_target_blindness.txt", "w") as fh:
        fh.write(f"UNSW-NB15: included families and quotas identical for T=Fuzzers (c2) and T=Exploits (c3) "
                 f"in every seed: {same}\n")
        for cell in fams.columns:
            fh.write(f"{cell}: distinct family sets across seeds: {fams[cell].nunique()} -> {fams[cell].iloc[0]}\n")
        for cell, g in q.groupby("cell"):
            tgt = g.target.iloc[0]
            qt = g[g.family == tgt].quota.unique()
            fh.write(f"{cell}: target {tgt} quota {sorted(qt)}; other quotas {sorted(g[g.family != tgt].quota.unique())}\n")
    return same


if __name__ == "__main__":
    allps, raws = study4()
    ck = pd.read_csv(OUT / "A_study4_check_against_record.csv")
    print("A max |diff| damage, stall:", ck.damage_absdiff.max(), ck.stall_absdiff.max())
    p, desc = paired(allps)
    s3 = study3_recall()
    t, both = recall_table(allps, s3)
    print(t.round(2).to_string())
    threshold_sensitivity(both)
    s, agree = replay(raws)
    print("F replay agreement:", agree)
    print(s.round(2).to_string())
    print(study5().round(2).to_string())
    print(online().round(2).to_string())
    print("I same quotas c2/c3:", target_blindness())
