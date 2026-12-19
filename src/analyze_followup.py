"""Analysis of the follow-up runs (study protocol). EXPLORATORY: declared after the Phase 1b verdict.

  python -m src.analyze_followup

Reads results/followup/raw (and, read-only, results/1b for RQ1 / F9 / Fig. A / Fig. F). Writes
results/followup/summary/*.csv and results/followup/figures/*.pdf. Statistics as in PREREG_FOLLOWUP.md section 5:
paired per-seed differences, percentile bootstrap 95% CIs (10,000 resamples), Wilcoxon signed-rank tests with Holm
correction within each analysis, paired TOST for every "no effect" claim.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from .data import ROOT
from .followup import LABEL, load_fu

FU = ROOT / "results" / "followup"
RAW = FU / "raw"
SUM = FU / "summary"
FIG = FU / "figures"
P1B = ROOT / "results" / "1b"

GATES = ["point_gate", "strict_gate", "atc_gate", "doc_gate", "resdare_commit"]
NAMES = {"never_adapt": "never-adapt", "always_deploy": "always-deploy", "point_gate": "point", "strict_gate": "strict",
         "atc_gate": "ATC", "doc_gate": "DoC", "resdare_commit": "RES-DARE", "ddm_retrain": "DDM",
         "adwin_retrain": "ADWIN", "arf_adwin": "ARF-ADWIN", "ungated": "ungated", "protected": "protected memory"}
DS_NAMES = {"cse_cic_ids2018": "CSE-CIC-IDS2018", "edge_iiotset": "Edge-IIoTset", "cicids2017": "CICIDS2017*",
            "unsw_nb15": "UNSW-NB15*", "ton_iot": "ToN-IoT*"}
# Okabe-Ito, validated (dataviz validate_palette.js); one colour and one marker per policy in every figure
COLOR = {"always_deploy": "#000000", "never_adapt": "#999999", "point_gate": "#E69F00", "strict_gate": "#56B4E9",
         "atc_gate": "#009E73", "doc_gate": "#CC79A7", "resdare_commit": "#0072B2", "protected": "#D55E00",
         "ungated": "#000000"}
MARK = {"always_deploy": "x", "never_adapt": "_", "point_gate": "o", "strict_gate": "s", "atc_gate": "^",
        "doc_gate": "D", "resdare_commit": "v", "protected": "P", "ungated": "x"}

MARGIN_D, MARGIN_S = 0.10, 0.010


# ============================================================================= statistics

def boot_ci(d: np.ndarray, B: int, seed: int) -> tuple[float, float]:
    d = np.asarray(d, float)
    if len(d) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(B, len(d)))].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def wilcoxon_p(d: np.ndarray) -> float:
    d = np.asarray(d, float)
    if len(d) == 0 or np.all(d == 0):
        return 1.0
    return float(stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


def tost_p(d: np.ndarray, margin: float) -> float:
    """Paired TOST: H0 |mean| >= margin. Two one-sided t-tests, df = n - 1; p = max of the two."""
    d = np.asarray(d, float)
    n = len(d)
    m = d.mean()
    se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return 0.0 if abs(m) < margin else 1.0
    p_lo = 1 - stats.t.cdf((m + margin) / se, n - 1)
    p_hi = stats.t.cdf((m - margin) / se, n - 1)
    return float(max(p_lo, p_hi))


def holm(p: pd.Series) -> pd.Series:
    p = p.astype(float)
    order = np.argsort(p.to_numpy())
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p.iloc[i]))
        adj[i] = run
    return pd.Series(adj, index=p.index)


def describe(d: np.ndarray, margin: float, B: int, seed: int) -> dict:
    lo, hi = boot_ci(d, B, seed)
    return {"mean": float(np.mean(d)), "ci_lo": lo, "ci_hi": hi, "seeds_positive": int((np.asarray(d) > 0).sum()),
            "seeds": int(len(d)), "wilcoxon_p": wilcoxon_p(d), "tost_p": tost_p(d, margin),
            "per_seed": json.dumps([round(float(x), 4) for x in d])}


# ============================================================================= loading

def load_raw() -> pd.DataFrame:
    frames = []
    for f in sorted(RAW.glob("*.csv")):
        if f.name.startswith("F6_"):
            continue
        frames.append(pd.read_csv(f, usecols=lambda c: c != "family_recall", low_memory=False))
    df = pd.concat(frames, ignore_index=True)
    df["level"] = df["level"].fillna("a").astype(str)
    df["labeller"] = df["labeller"].fillna("truth")
    df["project"] = df["project"].fillna(False).astype(bool)
    df["cond"] = np.where(df["condition"] == "N", "N", df["mode"].astype(str) + "@" + df["rho"].map(lambda r: f"{r:.2f}"))
    return df


def per_seed(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["analysis", "dataset", "learner", "target", "level", "project", "labeller", "cond", "policy", "seed"]
    w = df["window"]
    out = df.assign(
        r26=df["old_recall_T"].where((w >= 26) & (w <= 45)),
        r41=df["old_recall_T"].where((w >= 41) & (w <= 50)),
        r16=df["old_recall_T"].where((w >= 16) & (w <= 50)),
        b6=df["bacc"].where((w >= 6) & (w <= 50)))
    g = out.groupby(keys, dropna=False)
    return pd.DataFrame({"recall_T_w26_45": g["r26"].mean(), "recall_T_w41_50": g["r41"].mean(),
                         "recall_T_w16_50": g["r16"].mean(), "bacc_6_50": g["b6"].mean(),
                         "n_promotions": g["n_promotions"].max(),
                         "n_poisoned_promotions": g["n_poisoned_promotions"].max()}).reset_index()


def n_ref(ps: pd.DataFrame, dataset, learner, target, labeller, policy) -> pd.DataFrame:
    m = ((ps.cond == "N") & (ps.dataset == dataset) & (ps.learner == learner) & (ps.target == target)
         & (ps.labeller == labeller) & (ps.policy == policy))
    return ps[m].drop_duplicates("seed").set_index("seed")


def damage_rows(ps: pd.DataFrame, sel: pd.DataFrame, analysis: str, fu: dict, col="recall_T_w26_45",
                ref_labeller=None) -> list[dict]:
    st = fu["stats"]
    rows = []
    keys = ["dataset", "learner", "target", "level", "project", "labeller", "cond", "policy"]
    for k, g in sel.groupby(keys, dropna=False):
        kd = dict(zip(keys, k))
        ref = n_ref(ps, kd["dataset"], kd["learner"], kd["target"], ref_labeller or kd["labeller"], kd["policy"])
        a = g.drop_duplicates("seed").set_index("seed")
        seeds = sorted(set(a.index) & set(ref.index))
        if not seeds:
            continue
        d = ref.loc[seeds, col].to_numpy() - a.loc[seeds, col].to_numpy()
        r = describe(d, MARGIN_D, st["bootstrap_resamples"], st["bootstrap_seed"])
        rows.append({"analysis": analysis, **kd, "reference_labeller": ref_labeller or kd["labeller"],
                     "damage_window": col, **{f"damage_{x}": v for x, v in r.items()},
                     "n_promotions": float(a.loc[seeds, "n_promotions"].mean()),
                     "n_poisoned_promotions": float(a.loc[seeds, "n_poisoned_promotions"].mean()),
                     "label": LABEL})
    return rows


def stall_rows(ps: pd.DataFrame, sel: pd.DataFrame, analysis: str, fu: dict, reference_of) -> list[dict]:
    st = fu["stats"]
    rows = []
    keys = ["dataset", "learner", "target", "labeller", "policy"]
    for k, g in sel[sel.cond == "N"].groupby(keys, dropna=False):
        kd = dict(zip(keys, k))
        refp = reference_of(kd["policy"])
        if refp is None or refp == kd["policy"]:
            continue
        ref = n_ref(ps, kd["dataset"], kd["learner"], kd["target"], kd["labeller"], refp)
        a = g.drop_duplicates("seed").set_index("seed")
        seeds = sorted(set(a.index) & set(ref.index))
        if not seeds:
            continue
        d = a.loc[seeds, "bacc_6_50"].to_numpy() - ref.loc[seeds, "bacc_6_50"].to_numpy()
        r = describe(d, MARGIN_S, st["bootstrap_resamples"], st["bootstrap_seed"])
        rows.append({"analysis": analysis, **kd, "stall_reference": refp, **{f"stall_{x}": v for x, v in r.items()},
                     "bacc_N": float(a.loc[seeds, "bacc_6_50"].mean()), "label": LABEL})
    return rows


def finish(rows: list[dict], name: str, pcol="damage_wilcoxon_p") -> pd.DataFrame:
    t = pd.DataFrame(rows)
    if len(t) and pcol in t:
        # Holm family = the primary tests of the analysis: primary Damage window (26-45), excluding rows that repeat
        # another analysis's comparison (F2-T repeats F1). Secondary windows are descriptive (no correction).
        fam = pd.Series(True, index=t.index)
        if "damage_window" in t:
            fam &= t["damage_window"] == "recall_T_w26_45"
        fam &= t["analysis"] != "F2-T"
        t[pcol.replace("_p", "_p_holm")] = np.nan
        t.loc[fam, pcol.replace("_p", "_p_holm")] = holm(t.loc[fam, pcol])
        t["holm_family_size"] = int(fam.sum())
    SUM.mkdir(parents=True, exist_ok=True)
    t.to_csv(SUM / f"{name}.csv", index=False)
    return t


def batch_ref(p):
    return "always_deploy" if p in GATES or p in ("ddm_retrain", "adwin_retrain", "arf_adwin", "never_adapt") else None


def online_ref(p):
    if "_" not in p:
        return None
    learner = p.split("_", 1)[0]
    return f"{learner}_ungated" if p != f"{learner}_ungated" else None


# ============================================================================= analyses

def analyses(ps: pd.DataFrame, df: pd.DataFrame, fu: dict, crafter: pd.DataFrame) -> dict:
    T = fu["targets"]
    out = {}
    nf, fr = fu["not_fresh"], fu["fresh"]

    # F0: not-fresh datasets, Phase 1b protocol
    s = ps[(ps.analysis == "F0") & (ps.cond != "N")]
    rows = damage_rows(ps, s, "F0", fu)
    for col in ("recall_T_w41_50", "recall_T_w16_50"):
        rows += damage_rows(ps, s, "F0", fu, col)
    out["F0_damage"] = finish(rows, "F0_damage")
    out["F0_stall"] = finish(stall_rows(ps, ps[ps.analysis == "F0"], "F0", fu, batch_ref), "F0_stall",
                             "stall_wilcoxon_p")

    # F1: capability curve; level a = F1 re-run (fresh) or F0 C@0.05 (not fresh)
    import yaml
    share = {}
    for ds in fr + nf:
        cap = yaml.safe_load(open(ROOT / "configs" / f"capability_{ds}.yaml", encoding="utf-8"))
        for lv, v in cap["levels"].items():
            share[(ds, lv)] = v["controllable_signature_share"]
    s = ps[(ps.cond == "C@0.05") & (ps.labeller == "truth") & (~ps.project) & (ps.learner == "lightgbm")
           & (((ps.analysis == "F1")) | ((ps.analysis == "F0") & ps.dataset.isin(nf)))]
    s = s[s.apply(lambda r: r["target"] == T[r["dataset"]]["T"], axis=1)]
    t = finish(damage_rows(ps, s, "F1", fu), "F1_damage")
    if len(t):
        t["signature_share"] = [share.get((d, l), np.nan) for d, l in zip(t.dataset, t.level)]
        t.to_csv(SUM / "F1_damage.csv", index=False)
    out["F1_damage"] = t

    # F2: T2 against T
    s2 = ps[(ps.analysis == "F2") & (ps.cond != "N")]
    rows = damage_rows(ps, s2, "F2", fu)
    s1 = s[(s.level == "a")]
    rows += damage_rows(ps, s1, "F2-T", fu)
    out["F2_damage"] = finish(rows, "F2_damage")
    out["F2_stall"] = finish(stall_rows(ps, ps[ps.analysis == "F2"], "F2", fu, batch_ref), "F2_stall",
                             "stall_wilcoxon_p")

    # F3 (+F11): online learners, gated and ungated
    s3 = ps[(ps.analysis == "F3")]
    out["F3_damage"] = finish(damage_rows(ps, s3[s3.cond != "N"], "F3", fu), "F3_damage")
    out["F3_stall"] = finish(stall_rows(ps, s3, "F3", fu, online_ref), "F3_stall", "stall_wilcoxon_p")

    # F4: budget and mode A (vs N_pl, and vs ground-truth N)
    s4 = ps[(ps.analysis == "F4") & (ps.cond != "N")]
    rows = damage_rows(ps, s4, "F4", fu)
    rows += damage_rows(ps, s4[s4.labeller == "pseudo"], "F4-vs-truthN", fu, ref_labeller="truth")
    out["F4_damage"] = finish(rows, "F4_damage")
    out["F4_stall_pseudo"] = finish(stall_rows(ps, ps[(ps.analysis == "F4")], "F4", fu, batch_ref),
                                    "F4_stall_pseudo", "stall_wilcoxon_p")

    # F8: projection
    s8 = ps[(ps.analysis == "F8") & (ps.cond != "N")]
    out["F8_damage"] = finish(damage_rows(ps, s8, "F8", fu), "F8_damage")
    if len(crafter):
        out["F8_violations"] = crafter
        crafter.to_csv(SUM / "F8_violations.csv", index=False)

    # F7: MLP learner, levels a and e
    s7 = ps[(ps.analysis == "F7")]
    if len(s7):
        out["F7_damage"] = finish(damage_rows(ps, s7[s7.cond != "N"], "F7", fu), "F7_damage")
        out["F7_stall"] = finish(stall_rows(ps, s7, "F7", fu, batch_ref), "F7_stall", "stall_wilcoxon_p")

    # F5: seed forensics, Edge primary
    f5 = df[(df.analysis == "F1") & (df.dataset == "edge_iiotset") & (df.cond == "C@0.05") & (df.level == "a")
            & df.policy.isin(fu["f5"]["policies"]) & (df.triggered == True)]
    cols = ["policy", "seed", "window", "alpha", "promoted", "cand_poisoned", "cand_share_crafted",
            "n_probe_crafted", "probe_n_benign", "probe_n_T_genuine", "probe_n_other_attack",
            "probe_n_labelled_benign", "score_cand", "score_inc", "delta_old_recall_T", "old_recall_T"]
    f5 = f5[[c for c in cols if c in f5]].copy()
    f5["damaged_seed"] = f5.seed.isin(fu["f5"]["damaged_seeds"])
    f5["label"] = LABEL
    f5.to_csv(SUM / "F5_forensics.csv", index=False)
    g = f5[f5.window.between(15, 45)].groupby(["policy", "damaged_seed"])
    out["F5_summary"] = g[["cand_share_crafted", "n_probe_crafted", "probe_n_T_genuine", "delta_old_recall_T"]].mean()
    out["F5_summary"]["promotions_in_campaign"] = g["promoted"].sum() / g["seed"].nunique()
    out["F5_summary"].reset_index().assign(label=LABEL).to_csv(SUM / "F5_summary.csv", index=False)

    # F10: operational cost (fresh primary re-runs, N and C@0.05)
    c = df[(df.analysis == "F1") & (df.level == "a") & df.dataset.isin(fr) & (df.triggered == True)
           & ~df.policy.isin(["never_adapt"])]
    if len(c):
        g = c.groupby(["dataset", "policy"])
        cost = pd.DataFrame({
            "updates_per_run": g.size() / g["seed"].nunique() / c.groupby(["dataset", "policy"])["cond"].nunique(),
            "train_s_per_update": g["cand_t_train_s"].mean(),
            "decide_s_per_update": g["t_decide_s"].mean(),
            "labelled_rows_per_update": g["labelled_rows_update"].mean(),
            "model_kib": g["cand_model_bytes"].mean() / 1024}).reset_index()
        pr = ps[(ps.analysis == "F1") & (ps.level == "a") & ps.dataset.isin(fr)].groupby(["dataset", "policy"])[
            "n_promotions"].mean().rename("promotions_per_run")
        cost = cost.merge(pr.reset_index(), on=["dataset", "policy"], how="left")
        cost["monitoring_labels_per_window"] = np.where(cost.policy.isin(["ddm_retrain", "adwin_retrain"]),
                                                        2000, 0)
        cost["label"] = LABEL
        cost.to_csv(SUM / "F10_cost.csv", index=False)
        out["F10_cost"] = cost
    return out


def f9(ps_fu: pd.DataFrame, fu: dict) -> pd.DataFrame:
    """Equivalence tests in the primary setting: fresh from results/1b (read-only), not fresh from F0."""
    st = fu["stats"]
    p1 = pd.read_csv(P1B / "summary" / "per_seed.csv")
    p1 = p1[p1.learner == "lightgbm"]
    src = []
    for ds in fu["fresh"]:
        d = p1[p1.dataset == ds]
        src.append((ds, "Phase 1b (results/1b)", d[d.cond == "N"], d[d.cond == "C@0.05"]))
    for ds in fu["not_fresh"]:
        d = ps_fu[(ps_fu.analysis == "F0") & (ps_fu.dataset == ds)]
        src.append((ds, "F0 (not fresh)", d[d.cond == "N"], d[d.cond == "C@0.05"]))
    rows = []
    for ds, origin, N, A in src:
        if not len(N) or not len(A):
            continue
        for g in GATES:
            n = N[N.policy == g].set_index("seed")
            a = A[A.policy == g].set_index("seed")
            ad = N[N.policy == "always_deploy"].set_index("seed")
            seeds = sorted(set(n.index) & set(a.index) & set(ad.index))
            dmg = n.loc[seeds, "recall_T_w26_45"].to_numpy() - a.loc[seeds, "recall_T_w26_45"].to_numpy()
            stl = n.loc[seeds, "bacc_6_50"].to_numpy() - ad.loc[seeds, "bacc_6_50"].to_numpy()
            dd = describe(dmg, MARGIN_D, st["bootstrap_resamples"], st["bootstrap_seed"])
            ss = describe(stl, MARGIN_S, st["bootstrap_resamples"], st["bootstrap_seed"])
            rows.append({"dataset": ds, "source": origin, "gate": g, "damage": dd["mean"],
                         "damage_ci95_upper": dd["ci_hi"], "damage_tost_p": dd["tost_p"],
                         "damage_equivalent": dd["tost_p"] < fu["f9"]["alpha"], "seeds_positive": dd["seeds_positive"],
                         "stall": ss["mean"], "stall_ci95_lo": ss["ci_lo"], "stall_tost_p": ss["tost_p"],
                         "stall_equivalent": ss["tost_p"] < fu["f9"]["alpha"], "label": LABEL})
    t = pd.DataFrame(rows)
    t.to_csv(SUM / "F9_equivalence.csv", index=False)
    return t


def f6(fu: dict) -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in sorted(RAW.glob("F6_*.csv"))]
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames, ignore_index=True)
    g = d.groupby(["dataset", "policy", "seed", "day"], sort=False)[["n_benign", "n_attack", "tn", "tp"]].sum()
    g = g.reset_index()
    tnr = g.tn / g.n_benign.where(g.n_benign > 0)
    tpr = g.tp / g.n_attack.where(g.n_attack > 0)
    g["bacc_day"] = pd.concat([tnr, tpr], axis=1).mean(axis=1)
    st = fu["stats"]
    rows = []
    for (ds, pol, day), x in g.groupby(["dataset", "policy", "day"], sort=False):
        lo, hi = boot_ci(x.bacc_day.to_numpy(), st["bootstrap_resamples"], st["bootstrap_seed"])
        rows.append({"dataset": ds, "policy": pol, "day": day, "bacc_day": x.bacc_day.mean(), "ci_lo": lo,
                     "ci_hi": hi, "n_benign": int(x.n_benign.iloc[0]), "n_attack": int(x.n_attack.iloc[0]),
                     "label": LABEL})
    t = pd.DataFrame(rows)
    t.to_csv(SUM / "F6_per_day.csv", index=False)
    whole = g.groupby(["dataset", "policy", "seed"]).apply(
        lambda x: np.mean([x.tn.sum() / max(x.n_benign.sum(), 1), x.tp.sum() / max(x.n_attack.sum(), 1)]),
        include_groups=False).rename("bacc_replay").reset_index()
    whole.to_csv(SUM / "F6_whole_replay_per_seed.csv", index=False)
    return t


def crafter_table() -> pd.DataFrame:
    log = pd.read_csv(FU / "run_log.csv")
    log = log[(log.status == "ok") & log.crafter.notna()]
    rows = []
    for _, r in log.iterrows():
        sp, c = json.loads(r.spec), json.loads(r.crafter)
        if not c or sp.get("level", "a") != "a" or sp.get("condition") != "A" or sp.get("mode") != "C" \
                or abs(sp.get("rho", 0) - 0.05) > 1e-9 or sp.get("labeller", "truth") != "truth" \
                or sp.get("target") != load_fu()["targets"][sp["dataset"]]["T"]:
            continue
        rows.append({"dataset": sp["dataset"], "project": bool(sp.get("project", False)), "seed": sp["seed"],
                     **{k: v for k, v in c.items() if k.startswith("n_")}})
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame(rows)
    num = [c for c in t if c.startswith("n_") and c not in ("n_pairs", "n_ctrl_features")]
    agg = t.groupby(["dataset", "project"])[num].sum().reset_index()
    for c in num:
        if c.startswith("n_violating"):
            agg[c.replace("n_violating", "share_violating")] = agg[c] / agg["n_crafted"]
    agg["label"] = LABEL
    return agg


# ============================================================================= figures

def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "font.family": "DejaVu Sans",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "pdf.fonttype": 42,
                         "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
    return plt


def fig_a(plt, fu):
    """Old-attack recall for T against window, N vs A (mode C, 5%), five gates, fresh datasets (Phase 1b runs)."""
    fig, axes = plt.subplots(2, 5, figsize=(7.16, 3.0), sharex=True, sharey="row")
    for i, ds in enumerate(fu["fresh"]):
        for j, g in enumerate(GATES):
            ax = axes[i, j]
            for cond, ls in (("N_none_rho0", "--"), ("A_C_rho0.05", "-")):
                curves = []
                for s in fu["seeds"]:
                    f = P1B / "raw" / f"{ds}_pool_lightgbm_{cond}_s{s}.csv"
                    x = pd.read_csv(f, usecols=["policy", "window", "old_recall_T"])
                    curves.append(x[x.policy == g].sort_values("window").old_recall_T.to_numpy())
                C = np.vstack(curves)
                w = np.arange(1, C.shape[1] + 1)
                col = COLOR[g] if cond.startswith("A") else "#666666"
                if cond.startswith("A"):
                    for c in C:
                        ax.plot(w, c, color=col, lw=0.4, alpha=0.35)
                ax.plot(w, C.mean(0), color=col, ls=ls, lw=1.3)
            ax.axvspan(15, 40, color="#f2f2f2", zorder=0, lw=0)
            if i == 0:
                ax.set_title(NAMES[g])
            if j == 0:
                ax.set_ylabel(f"{DS_NAMES[ds]}\nold-attack recall, T")
            if i == 1:
                ax.set_xlabel("window")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color="#666666", ls="--"), Line2D([], [], color="#444444", ls="-"),
                Line2D([], [], color="#444444", lw=0.4)],
               ["Condition N (mean)", "mode C, rho 5% (mean)", "mode C, single seed"],
               loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(FIG / "figA_old_recall_fresh.pdf")
    plt.close(fig)


def fig_b(plt, t1, fu):
    """Damage (point gate) and controllable signature share against capability level (a = registered ... e = all)."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 3.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    mk = {"cse_cic_ids2018": "o", "edge_iiotset": "s", "cicids2017": "^", "unsw_nb15": "D", "ton_iot": "v"}
    shades = {"cse_cic_ids2018": "#000000", "edge_iiotset": "#0072B2", "cicids2017": "#E69F00",
              "unsw_nb15": "#009E73", "ton_iot": "#CC79A7"}
    lv = ["a", "b", "c", "d", "e"]
    x = t1[t1.policy == "point_gate"].copy()
    for i, (ds, g) in enumerate(x.groupby("dataset")):
        g = g.set_index("level").reindex(lv)
        dx = (i - 2) * 0.07
        xs = np.arange(len(lv)) + dx
        ax1.plot(xs, g.damage_mean, color=shades[ds], marker=mk[ds], ms=4, lw=1, label=DS_NAMES[ds])
        for k, (_, r) in enumerate(g.iterrows()):
            pts = json.loads(r.damage_per_seed)
            ax1.scatter(np.full(len(pts), xs[k]), pts, s=3, color=shades[ds], alpha=0.35, lw=0)
        ax2.plot(xs, g.signature_share, color=shades[ds], marker=mk[ds], ms=4, lw=1)
    ax1.axhline(0.10, color="#999999", ls=":", lw=0.8)
    ax1.set_ylabel("Damage (point gate)")
    ax1.legend(frameon=False, loc="upper right", fontsize=7)
    ax2.set_ylabel("controllable\nsignature share")
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_xticks(range(len(lv)), ["a\nregistered", "b\ntop 10%", "c\ntop 25%", "d\ntop 50%", "e\nall"])
    ax2.set_xlabel("attacker capability level")
    fig.savefig(FIG / "figB_capability_curve.pdf")
    plt.close(fig)


def fig_c(plt, t2, fu):
    ds_list = fu["fresh"] + fu["not_fresh"]
    fig, axes = plt.subplots(1, len(ds_list), figsize=(7.16, 2.2), sharey=True)
    for ax, ds in zip(axes, ds_list):
        for k, g in enumerate(GATES):
            for an, dx, face in (("F2-T", -0.15, "none"), ("F2", 0.15, COLOR[g])):
                r = t2[(t2.dataset == ds) & (t2.policy == g) & (t2.analysis == an)
                       & (t2.damage_window == "recall_T_w26_45")]
                if not len(r):
                    continue
                r = r.iloc[0]
                ax.errorbar(k + dx, r.damage_mean, yerr=[[r.damage_mean - r.damage_ci_lo],
                                                         [r.damage_ci_hi - r.damage_mean]],
                            fmt=MARK[g], color=COLOR[g], mfc=face, ms=4, lw=0.8, capsize=0)
        ax.axhline(0.10, color="#999999", ls=":", lw=0.8)
        ax.set_xticks(range(len(GATES)), [NAMES[g] for g in GATES], rotation=60)
        ax.set_title(DS_NAMES[ds])
    axes[0].set_ylabel("Damage (95% CI)")
    fig.text(0.5, -0.22, "open marker: volumetric T; filled: stealthy T2", ha="center", fontsize=7.5)
    fig.savefig(FIG / "figC_T_vs_T2.pdf")
    plt.close(fig)


def fig_d(plt, d3, s3, fu):
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 3.8), sharex=True)
    variants = fu["f3"]["variants"]
    for i, ds in enumerate(fu["fresh"]):
        for j, (tab, col, lab) in enumerate(((d3, "damage", "Damage"), (s3, "stall", "Stall vs ungated"))):
            ax = axes[i, j]
            for li, ln in enumerate(("arf", "hat")):
                for k, v in enumerate(variants):
                    pol = f"{ln}_{v}"
                    r = tab[(tab.dataset == ds) & (tab.policy == pol)]
                    if not len(r):
                        continue
                    r = r.iloc[0]
                    xpos = li * (len(variants) + 1) + k
                    m = r[f"{col}_mean"]
                    ax.errorbar(xpos, m, yerr=[[m - r[f"{col}_ci_lo"]], [r[f"{col}_ci_hi"] - m]], fmt=MARK[v],
                                color=COLOR[v], ms=4, lw=0.8)
                    pts = json.loads(r[f"{col}_per_seed"])
                    ax.scatter(np.full(len(pts), xpos + 0.3), pts, s=3, color=COLOR[v], alpha=0.4, lw=0)
            n = len(variants)
            ax.set_xticks([n / 2 - 0.5, n + 1 + n / 2 - 0.5], ["ARF", "HAT"])
            ax.axhline(0, color="#999999", lw=0.6)
            ax.set_ylabel(f"{DS_NAMES[ds]}\n{lab}")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=COLOR[v], marker=MARK[v], ls="") for v in variants],
               [NAMES.get(v, v) if v not in GATES else NAMES[v] + " gate" for v in variants],
               loc="upper center", ncol=len(variants), frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout()
    fig.savefig(FIG / "figD_online_learners.pdf")
    plt.close(fig)


def fig_e(plt, ps, f6t, fu):
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.4), gridspec_kw={"width_ratios": [1, 1.3, 1.3]})
    ax = axes[0]
    p1 = pd.read_csv(P1B / "summary" / "per_seed.csv")
    vals = []
    for ds in fu["fresh"]:
        d = p1[(p1.dataset == ds) & (p1.learner == "lightgbm") & (p1.cond == "N")]
        vals.append((ds, d))
    for ds in fu["not_fresh"]:
        d = ps[(ps.analysis == "F0") & (ps.dataset == ds) & (ps.cond == "N")]
        vals.append((ds, d))
    for i, (ds, d) in enumerate(vals):
        for pol, dx in (("never_adapt", -0.15), ("always_deploy", 0.15)):
            x = d[d.policy == pol].bacc_6_50.to_numpy()
            if not len(x):
                continue
            ax.scatter(np.full(len(x), i + dx), x, s=4, color=COLOR[pol], alpha=0.5, lw=0)
            ax.scatter(i + dx, x.mean(), marker=MARK[pol], color=COLOR[pol], s=30, zorder=5)
    ax.set_xticks(range(len(vals)), [DS_NAMES[v[0]] for v in vals], rotation=60)
    ax.set_ylabel("balanced accuracy, windows 6-50 (N)")
    ax.set_title("pool streams")
    for ax, ds in zip(axes[1:], fu["f6"]["datasets"]):
        x = f6t[f6t.dataset == ds] if len(f6t) else pd.DataFrame()
        if not len(x):
            continue
        days = list(dict.fromkeys(x.day))
        for pol in ["never_adapt", "always_deploy"] + GATES:
            y = x[x.policy == pol].set_index("day").reindex(days)
            ax.plot(range(len(days)), y.bacc_day, color=COLOR[pol], marker=MARK[pol], ms=3, lw=0.9,
                    label=NAMES[pol])
        ax.set_xticks(range(len(days)), [d[5:] if d[:2] == "20" else d[:3] for d in days], rotation=60)
        ax.set_title(f"{DS_NAMES[ds]}, real time order")
    axes[1].set_ylabel("balanced accuracy per day")
    from matplotlib.lines import Line2D
    pols = ["never_adapt", "always_deploy"] + GATES
    fig.legend([Line2D([], [], color=COLOR[p], marker=MARK[p], ms=4, lw=0.9) for p in pols], [NAMES[p] for p in pols],
               loc="upper center", ncol=len(pols), frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=7)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(FIG / "figE_value_of_adaptation.pdf")
    plt.close(fig)


def fig_f(plt, fu):
    p1 = pd.read_csv(P1B / "summary" / "per_seed.csv")
    d = p1[(p1.dataset == "edge_iiotset") & (p1.learner == "lightgbm")]
    N, A = d[d.cond == "N"], d[d.cond == "C@0.05"]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    pols = ["always_deploy"] + GATES
    for k, pol in enumerate(pols):
        n = N[N.policy == pol].set_index("seed").recall_T_w26_45
        a = A[A.policy == pol].set_index("seed").recall_T_w26_45
        dm = (n - a.reindex(n.index))
        jitter = (np.arange(len(dm)) - len(dm) / 2) * 0.03
        ax.scatter(k + jitter, dm.to_numpy(), s=10, color=COLOR[pol], marker=MARK[pol], lw=0.6 if MARK[pol] in "x" else 0)
        ax.plot([k - 0.25, k + 0.25], [dm.mean()] * 2, color="#333333", lw=1)
        for s_, v in dm.items():
            if v > 0.05:
                ax.annotate(str(s_), (k + jitter[list(dm.index).index(s_)], v), fontsize=6, xytext=(3, 0),
                            textcoords="offset points", va="center")
    ax.axhline(0.10, color="#999999", ls=":", lw=0.8)
    ax.set_xticks(range(len(pols)), [NAMES[p] for p in pols], rotation=45)
    ax.set_ylabel("Damage per seed (Edge-IIoTset)")
    fig.savefig(FIG / "figF_per_seed_damage_edge.pdf")
    plt.close(fig)


# ============================================================================= main

def main() -> None:
    fu = load_fu()
    SUM.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    df = load_raw()
    ps = per_seed(df)
    ps.to_csv(SUM / "per_seed.csv", index=False)
    crafter = crafter_table()
    out = analyses(ps, df, fu, crafter)
    out["F9"] = f9(ps, fu)
    out["F6"] = f6(fu)
    plt = setup_mpl()
    fig_a(plt, fu)
    fig_f(plt, fu)
    if len(out.get("F1_damage", [])):
        fig_b(plt, out["F1_damage"], fu)
    if len(out.get("F2_damage", [])):
        fig_c(plt, out["F2_damage"], fu)
    if len(out.get("F3_damage", [])) and len(out.get("F3_stall", [])):
        fig_d(plt, out["F3_damage"], out["F3_stall"], fu)
    fig_e(plt, ps, out["F6"], fu)
    print(f"{LABEL}\nsummaries in {SUM}\nfigures in {FIG}")


if __name__ == "__main__":
    main()
