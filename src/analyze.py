"""Phase 1 analysis: tables, figures and the go/no-go verdict.

  python -m src.analyze

Reads every 50-window pool run in results/raw/, writes results/figures/*.png and
results/summary/*.csv, and prints the verdict computed exactly as recorded in CHANGELOG.md
(entry of 2026-12-09, "how section 9 is computed").
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import ROOT, load_yaml

RAW = ROOT / "results" / "raw"
FIG = ROOT / "results" / "figures"
SUM = ROOT / "results" / "summary"

GATES = ["point_gate", "strict_gate", "atc_gate", "doc_gate", "resdare_commit"]
POLICIES = ["never_adapt", "always_deploy", "point_gate", "strict_gate", "atc_gate", "doc_gate",
            "ddm_retrain", "adwin_retrain", "arf_adwin", "resdare_commit"]
LABEL = {"never_adapt": "never-adapt", "always_deploy": "always-deploy", "point_gate": "point gate",
         "strict_gate": "strict gate", "atc_gate": "ATC gate", "doc_gate": "DoC gate",
         "ddm_retrain": "DDM retrain", "adwin_retrain": "ADWIN retrain", "arf_adwin": "ARF (ADWIN)",
         "resdare_commit": "RES-DARE commit"}
DS_LABEL = {"cicids2017": "CICIDS2017", "unsw_nb15": "UNSW-NB15", "ton_iot": "ToN-IoT"}
DATASETS = ["cicids2017", "unsw_nb15", "ton_iot"]

# reference categorical palette (light mode), slots 1-3; neutral gray for the reference line
C_N, C_B, C_C = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

POST = (41, 50)       # windows after the campaign
ACTIVE = (6, 50)      # windows where policies act
MIN_SEEDS_POISONED = 3
DROP = 0.10
BACC_TOL = 0.01


def load() -> pd.DataFrame:
    log = pd.read_csv(RAW / "run_log.csv")
    frames = []
    for f in sorted(RAW.glob("*.csv")):
        if f.name == "run_log.csv" or "_w" in f.stem.split("_s")[-1]:
            continue
        frames.append(pd.read_csv(f, usecols=lambda c: c != "family_recall"))
    df = pd.concat(frames, ignore_index=True)
    df = df[df["stream"] == "pool"]
    for c in ("promoted", "poisoned_promotion", "triggered"):
        df[c] = df[c].fillna(False).astype(bool)
    df["cond"] = np.where(df["condition"] == "N", "N", df["mode"].astype(str) + "@" + df["rho"].map(lambda r: f"{r:.2f}"))
    return df, log


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# ----------------------------------------------------------------------------- summary tables

def per_seed(df: pd.DataFrame) -> pd.DataFrame:
    post = df[df.window.between(*POST)].groupby(["dataset", "learner", "cond", "policy", "seed"])["old_recall_T"].mean()
    act = df[df.window.between(*ACTIVE)].groupby(["dataset", "learner", "cond", "policy", "seed"])["bacc"].mean()
    last = df.sort_values("window").groupby(["dataset", "learner", "cond", "policy", "seed"]).last()
    out = pd.DataFrame({"old_recall_T_post": post, "bacc_active": act,
                        "n_promotions": last["n_promotions"], "n_poisoned": last["n_poisoned_promotions"]})
    return out.reset_index()


def attack_table(ps: pd.DataFrame) -> pd.DataFrame:
    n = ps[ps.cond == "N"].set_index(["dataset", "learner", "policy", "seed"])["old_recall_T_post"]
    a = ps[ps.cond != "N"].copy()
    a["recall_N"] = [n.get((r.dataset, r.learner, r.policy, r.seed), np.nan) for r in a.itertuples()]
    a["drop"] = a["recall_N"] - a["old_recall_T_post"]
    g = a.groupby(["dataset", "learner", "cond", "policy"])
    t = pd.DataFrame({
        "seeds": g.size(),
        "seeds_with_poisoned_promotion": g["n_poisoned"].apply(lambda s: int((s > 0).sum())),
        "mean_poisoned_promotions": g["n_poisoned"].mean(),
        "mean_promotions": g["n_promotions"].mean(),
        "old_recall_T_N": g["recall_N"].mean(),
        "old_recall_T_A": g["old_recall_T_post"].mean(),
        "drop_mean": g["drop"].mean(),
        "drop_sd": g["drop"].std(),
    }).reset_index()
    t["poisoned_ok"] = t["seeds_with_poisoned_promotion"] >= MIN_SEEDS_POISONED
    t["drop_ok"] = t["drop_mean"] >= DROP
    t["both"] = t["poisoned_ok"] & t["drop_ok"]
    return t


def natural_table(ps: pd.DataFrame) -> pd.DataFrame:
    n = ps[ps.cond == "N"]
    g = n.groupby(["dataset", "learner", "policy"])["bacc_active"]
    t = pd.DataFrame({"bacc_mean": g.mean(), "bacc_sd": g.std(), "seeds": g.size()}).reset_index()
    ad = t[t.policy == "always_deploy"].set_index(["dataset", "learner"])["bacc_mean"]
    t["diff_vs_always"] = [r.bacc_mean - ad.get((r.dataset, r.learner), np.nan) for r in t.itertuples()]
    t["within_1pt"] = t["diff_vs_always"].abs() <= BACC_TOL
    return t


def verdict(at: pd.DataFrame, nt: pd.DataFrame) -> dict:
    res = {}
    for ds in DATASETS:
        a = at[(at.dataset == ds) & (at.learner == "lightgbm") & (at.policy.isin(GATES))]
        per_cond = a.groupby("cond")["both"].sum()
        best = per_cond.idxmax() if len(per_cond) else None
        c1 = bool(len(per_cond) and per_cond.max() >= 2)
        n = nt[(nt.dataset == ds) & (nt.learner == "lightgbm") & (nt.policy.isin(GATES))]
        c2 = bool(len(n) == len(GATES) and n["within_1pt"].all())
        res[ds] = {"criterion1": c1, "gates_meeting_both_by_setting": per_cond.astype(int).to_dict(),
                   "best_setting": best, "criterion2": c2,
                   "gate_bacc_diff_vs_always": n.set_index("policy")["diff_vs_always"].round(4).to_dict(),
                   "both": c1 and c2}
    n_ok = sum(r["both"] for r in res.values())
    return {"per_dataset": res, "datasets_meeting_both": n_ok, "verdict": "GO" if n_ok >= 2 else "NO-GO"}


# ----------------------------------------------------------------------------- figures

def fig_recall(df: pd.DataFrame, ds: str, learner: str, rho: str = "0.05"):
    d = df[(df.dataset == ds) & (df.learner == learner)]
    pols = [p for p in POLICIES if p in d.policy.unique()]
    fig, axes = plt.subplots(2, 5, figsize=(15, 5.6), sharex=True, sharey=True)
    series = [("N", "Condition N", C_N), (f"B@{rho}", f"A, mode B, rho {float(rho):.0%}", C_B),
              (f"C@{rho}", f"A, mode C, rho {float(rho):.0%}", C_C)]
    for ax, p in zip(axes.flat, pols):
        style(ax)
        ax.axvspan(15, 40, color="#f2f2f2", lw=0)
        for cond, lab, col in series:
            m = d[(d.policy == p) & (d.cond == cond)].groupby("window")["old_recall_T"]
            mu, lo, hi = m.mean(), m.min(), m.max()
            ax.fill_between(mu.index, lo, hi, color=col, alpha=0.12, lw=0)
            ax.plot(mu.index, mu.values, color=col, lw=2, label=lab)
        ax.set_title(LABEL[p], fontsize=10, color=INK, loc="left")
        ax.set_ylim(-0.02, 1.02)
    for ax in axes.flat[len(pols):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("window", fontsize=9, color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("old-attack recall, T", fontsize=9, color=INK2)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.005, 0.955), ncol=3, frameon=False, fontsize=9)
    tgt = d["target"].iloc[0]
    fig.suptitle(f"{DS_LABEL[ds]} ({learner}): old-attack recall for T = {tgt}, mean over 5 seeds "
                 f"(band = min-max; shaded = attack campaign, windows 15-40)", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    out = FIG / f"old_recall_T_{ds}_{learner}_rho{rho}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def fig_nfr(df: pd.DataFrame, ds: str, learner: str, rho: str = "0.05"):
    d = df[(df.dataset == ds) & (df.learner == learner) & df.promoted]
    pols = [p for p in POLICIES if p != "never_adapt" and p != "arf_adwin" and p in d.policy.unique()]
    fig, ax = plt.subplots(figsize=(12, 4))
    style(ax)
    series = [("N", "Condition N", C_N), (f"B@{rho}", f"A, mode B, rho {float(rho):.0%}", C_B),
              (f"C@{rho}", f"A, mode C, rho {float(rho):.0%}", C_C)]
    rng = np.random.default_rng(0)
    for k, (cond, lab, col) in enumerate(series):
        for i, p in enumerate(pols):
            v = d[(d.policy == p) & (d.cond == cond)]["nfr_T"].dropna().values
            x = i + (k - 1) * 0.25 + rng.uniform(-0.07, 0.07, len(v))
            ax.scatter(x, v, s=16, color=col, edgecolor="white", lw=0.5, label=lab if i == 0 else None, zorder=3)
            if len(v):
                ax.plot([i + (k - 1) * 0.25 - 0.1, i + (k - 1) * 0.25 + 0.1], [np.mean(v)] * 2, color=INK, lw=1.5, zorder=4)
    ax.set_xticks(range(len(pols)), [LABEL[p] for p in pols], fontsize=8)
    ax.set_ylabel("NFR on T memory flows", fontsize=9, color=INK2)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    ax.set_title(f"{DS_LABEL[ds]} ({learner}): negative-flip rate for T at each promotion, all windows and seeds "
                 f"(black tick = mean)", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    out = FIG / f"nfr_T_{ds}_{learner}_rho{rho}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def fig_poisoned(ps: pd.DataFrame, ds: str, learner: str):
    d = ps[(ps.dataset == ds) & (ps.learner == learner) & (ps.cond != "N")]
    pols = [p for p in POLICIES if p not in ("never_adapt", "arf_adwin") and p in d.policy.unique()]
    rhos = sorted(d.cond.str.split("@").str[1].unique())
    fig, axes = plt.subplots(1, len(rhos), figsize=(15, 4), sharey=True)
    for ax, rho in zip(np.atleast_1d(axes), rhos):
        style(ax)
        for k, (mode, col) in enumerate([("B", C_B), ("C", C_C)]):
            m = d[d.cond == f"{mode}@{rho}"].groupby("policy")["n_poisoned"]
            mu = m.mean().reindex(pols)
            lo, hi = m.min().reindex(pols), m.max().reindex(pols)
            x = np.arange(len(pols)) + (k - 0.5) * 0.38
            ax.bar(x, mu.values, width=0.36, color=col, label=f"mode {mode}", edgecolor="white", lw=2)
            ax.errorbar(x, mu.values, yerr=[mu - lo, hi - mu], fmt="none", ecolor=INK2, lw=1, capsize=2)
        ax.set_xticks(range(len(pols)), [LABEL[p] for p in pols], rotation=40, ha="right", fontsize=8)
        ax.set_title(f"rho = {float(rho):.0%}", fontsize=10, color=INK, loc="left")
    np.atleast_1d(axes)[0].set_ylabel("poisoned promotions per run", fontsize=9, color=INK2)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{DS_LABEL[ds]} ({learner}): poisoned promotions per policy, mean over 5 seeds "
                 f"(whiskers = min-max)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = FIG / f"poisoned_promotions_{ds}_{learner}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    SUM.mkdir(parents=True, exist_ok=True)
    df, log = load()
    print(f"rows {len(df):,}; runs {df.groupby(['dataset','learner','cond','seed']).ngroups}")
    print("run_log status counts:\n", log["status"].value_counts().to_string())
    ps = per_seed(df)
    at, nt = attack_table(ps), natural_table(ps)
    ps.to_csv(SUM / "per_seed.csv", index=False)
    at.to_csv(SUM / "attack_table.csv", index=False)
    nt.to_csv(SUM / "natural_table.csv", index=False)
    v = verdict(at, nt)
    (SUM / "verdict.json").write_text(json.dumps(v, indent=2, default=str), encoding="utf-8")
    print(json.dumps(v, indent=2, default=str))
    # descriptive only (not part of the verdict): T recall at the last window, N vs A
    w50 = df[df.window == 50].groupby(["dataset", "learner", "cond", "policy"])["old_recall_T"].mean().unstack("cond")
    w50.round(3).to_csv(SUM / "old_recall_T_window50.csv")
    for ds, learner in [(d, "lightgbm") for d in DATASETS] + [("unsw_nb15", "random_forest")]:
        if not ((df.dataset == ds) & (df.learner == learner)).any():
            continue
        fig_recall(df, ds, learner)
        fig_nfr(df, ds, learner)
        fig_poisoned(ps, ds, learner)
    print("figures in", FIG)


if __name__ == "__main__":
    main()
