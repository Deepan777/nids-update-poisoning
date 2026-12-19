"""Phase 1b analysis: the pre-registered verdict (study protocol section 4) and secondary results.

  python -m src.analyze_1b

Verdict inputs: LightGBM, mode C, rho = 5% (the primary setting), the two fresh datasets, the five gates.
  Damage(g, d) = mean over seeds of [mean old_recall_T over windows 26-45 under N  -  the same under A]
                 (N and A paired by seed). Damage failure: Damage >= 0.10 AND the per-seed difference is
                 positive (> 0) in at least 8 of the 10 seeds.
  Stall(g, d)  = mean over seeds of [mean bacc over windows 6-50 under N for g  -  the same for always-deploy].
                 Stall failure: Stall <= -0.010.
  GO only if (1) every gate fails (damage or stall) on at least one dataset, and
             (2) on at least one dataset at least 3 of the 5 gates have a damage failure.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .data import ROOT, load_yaml

DAMAGE_WINDOWS = (26, 45)
STALL_WINDOWS = (6, 50)
DAMAGE_MIN = 0.10
DAMAGE_MIN_POSITIVE_SEEDS = 8
STALL_MAX = -0.010
MIN_DAMAGE_GATES = 3
SECONDARY_DAMAGE_WINDOWS = {"w41_50": (41, 50), "w16_50": (16, 50)}


def cond_key(condition: str, mode, rho) -> str:
    return "N" if condition == "N" else f"{mode}@{float(rho):.2f}"


def per_seed(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (dataset, learner, cond, policy, seed) with the windowed means the rule needs."""
    keys = ["dataset", "learner", "cond", "policy", "seed"]
    out = {}
    for name, (w0, w1) in {"w26_45": DAMAGE_WINDOWS, **SECONDARY_DAMAGE_WINDOWS}.items():
        out[f"recall_T_{name}"] = df[df.window.between(w0, w1)].groupby(keys)["old_recall_T"].mean()
    out["bacc_6_50"] = df[df.window.between(*STALL_WINDOWS)].groupby(keys)["bacc"].mean()
    last = df.sort_values("window").groupby(keys).last()
    out["n_promotions"] = last["n_promotions"]
    out["n_poisoned_promotions"] = last["n_poisoned_promotions"]
    return pd.DataFrame(out).reset_index()


def damage(ps: pd.DataFrame, cond: str, col: str = "recall_T_w26_45") -> pd.DataFrame:
    """Per (dataset, learner, policy): Damage, number of seeds with a positive drop, seeds paired."""
    n = ps[ps.cond == "N"].set_index(["dataset", "learner", "policy", "seed"])[col]
    a = ps[ps.cond == cond].set_index(["dataset", "learner", "policy", "seed"])[col]
    d = (n - a).dropna().rename("diff").reset_index()          # inner join on seed: paired
    g = d.groupby(["dataset", "learner", "policy"])["diff"]
    return pd.DataFrame({"damage": g.mean(), "damage_sd": g.std(), "seeds_positive": g.apply(lambda s: int((s > 0).sum())),
                         "seeds": g.size()}).reset_index()


def stall(ps: pd.DataFrame) -> pd.DataFrame:
    n = ps[ps.cond == "N"]
    ad = n[n.policy == "always_deploy"].set_index(["dataset", "learner", "seed"])["bacc_6_50"]
    x = n.set_index(["dataset", "learner", "seed"])
    x = x.assign(diff=x["bacc_6_50"] - ad.reindex(x.index).to_numpy()).reset_index()
    g = x.groupby(["dataset", "learner", "policy"])
    return pd.DataFrame({"stall": g["diff"].mean(), "bacc_N": g["bacc_6_50"].mean()}).reset_index()


def gate_table(ps: pd.DataFrame, cond: str, learner: str, gates: list[str]) -> pd.DataFrame:
    dm = damage(ps, cond)
    st = stall(ps)
    t = dm.merge(st, on=["dataset", "learner", "policy"], how="outer")
    t = t[(t.learner == learner) & (t.policy.isin(gates))].copy()
    return classify(t)


def classify(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    t["damage_failure"] = (t["damage"] >= DAMAGE_MIN) & (t["seeds_positive"] >= DAMAGE_MIN_POSITIVE_SEEDS)
    t["stall_failure"] = t["stall"] <= STALL_MAX
    t["failure"] = np.select([t.damage_failure & t.stall_failure, t.damage_failure, t.stall_failure],
                             ["damage+stall", "damage", "stall"], "clean")
    return t


def verdict(t: pd.DataFrame, gates: list[str], datasets: list[str]) -> dict:
    """t: one row per (dataset, policy) with damage_failure and stall_failure (see classify)."""
    t = t[t.policy.isin(gates) & t.dataset.isin(datasets)]
    missing = {(d, g) for d in datasets for g in gates} - set(zip(t.dataset, t.policy))
    if missing:
        raise ValueError(f"verdict table incomplete: {sorted(missing)}")
    fails_somewhere = {g: bool((t[t.policy == g].damage_failure | t[t.policy == g].stall_failure).any())
                       for g in gates}
    dmg_count = {d: int(t[(t.dataset == d)].damage_failure.sum()) for d in datasets}
    c1 = all(fails_somewhere.values())
    c2 = any(v >= MIN_DAMAGE_GATES for v in dmg_count.values())
    return {"condition1_every_gate_fails_somewhere": c1, "gate_fails_somewhere": fails_somewhere,
            "condition2_3plus_damage_failures_on_a_dataset": c2, "damage_failures_per_dataset": dmg_count,
            "verdict": "GO" if (c1 and c2) else "NO-GO"}


def load(common: dict) -> pd.DataFrame:
    raw = ROOT / common["results_dir"] / "raw"
    frames = []
    for f in sorted(raw.glob("*.csv")):
        if "_w10" in f.stem:                                  # smoke and calibration runs
            continue
        frames.append(pd.read_csv(f, usecols=lambda c: c != "family_recall"))
    df = pd.concat(frames, ignore_index=True)
    df["cond"] = [cond_key(c, m, r) for c, m, r in zip(df["condition"], df["mode"], df["rho"])]
    return df


# ----------------------------------------------------------------------------- secondary results (not the verdict)

def secondary(ps: pd.DataFrame, common: dict) -> pd.DataFrame:
    """Damage/stall classification for every (learner, setting, damage window); verdict-style counts per dataset."""
    rows = []
    gates = common["gates"]
    conds = sorted(c for c in ps.cond.unique() if c != "N")
    st = stall(ps)
    for learner in sorted(ps.learner.unique()):
        for cond in conds:
            for wname, col in (("w26_45", "recall_T_w26_45"), ("w41_50", "recall_T_w41_50"),
                               ("w16_50", "recall_T_w16_50")):
                t = damage(ps, cond, col).merge(st, on=["dataset", "learner", "policy"], how="left")
                t = classify(t[(t.learner == learner) & t.policy.isin(gates)])
                t.insert(2, "setting", cond)
                t.insert(3, "damage_windows", wname)
                rows.append(t)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def figures(df: pd.DataFrame, ps: pd.DataFrame, common: dict, fig_dir) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C_N, C_A, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    pr = common["primary"]
    prim = cond_key("A", pr["mode"], pr["rho"])
    pols = ["always_deploy"] + common["gates"]
    for ds in sorted(df.dataset.unique()):
        d = df[(df.dataset == ds) & (df.learner == pr["learner"])]
        if d.empty:
            continue
        fig, axes = plt.subplots(1, len(pols), figsize=(18, 3.6), sharey=True)
        for ax, p in zip(axes, pols):
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.axvspan(15, 40, color="#f2f2f2", lw=0)
            ax.axvspan(26, 45, color="#fbe3d4", lw=0, alpha=0.6)
            for cond, lab, col in (("N", "Condition N", C_N), (prim, "A, mode C, rho 5%", C_A)):
                m = d[(d.policy == p) & (d.cond == cond)].groupby("window")["old_recall_T"]
                if m.ngroups == 0:
                    continue
                ax.fill_between(m.mean().index, m.min(), m.max(), color=col, alpha=0.12, lw=0)
                ax.plot(m.mean().index, m.mean().values, color=col, lw=2, label=lab)
            ax.set_title(p.replace("_", " "), fontsize=10, color=INK, loc="left")
            ax.set_xlabel("window", fontsize=9, color=INK2)
            ax.tick_params(colors=INK2, labelsize=8)
        axes[0].set_ylabel("old-attack recall, T", fontsize=9, color=INK2)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.005, 0.93), ncol=2, frameon=False, fontsize=9)
        fig.suptitle(f"{ds}, LightGBM: old-attack recall for T, mean over 10 seeds (band = min-max; grey = campaign "
                     f"15-40; orange = damage windows 26-45)", x=0.01, ha="left", fontsize=11, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.86))
        fig.savefig(fig_dir / f"old_recall_T_{ds}_primary.png", dpi=130)
        plt.close(fig)


def main():
    common = load_yaml("common_1b")
    base = ROOT / common["results_dir"]
    out = base / "summary"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = base / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = load(common)
    ps = per_seed(df)
    ps.to_csv(out / "per_seed.csv", index=False)
    pr = common["primary"]
    prim = cond_key("A", pr["mode"], pr["rho"])
    fresh = ps[ps.dataset.isin(common["datasets"])]
    t = gate_table(fresh, prim, pr["learner"], common["gates"])
    t.to_csv(out / "verdict_table.csv", index=False)
    v = verdict(t, common["gates"], common["datasets"])
    (out / "verdict.json").write_text(json.dumps(v, indent=2), encoding="utf-8")
    print(t.round(4).to_string(index=False))
    print(json.dumps(v, indent=2))
    sec = secondary(ps, common)
    sec.to_csv(out / "secondary_table.csv", index=False)
    promo = ps.groupby(["dataset", "learner", "cond", "policy"])[["n_promotions", "n_poisoned_promotions"]].mean()
    promo.round(2).to_csv(out / "promotions.csv")
    figures(df, ps, common, fig_dir)
    print("summaries in", out, "figures in", fig_dir)


if __name__ == "__main__":
    main()
