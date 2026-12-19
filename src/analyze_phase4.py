"""Phase 4 analysis (PREREG_PHASE4.md sections 5-7).

  python -m src.analyze_phase4

Reads results/phase4/raw/ and results/phase4/run_log.csv only. Writes results/phase4/summary/*.csv,
results/phase4/figures/figJ_adaptive_attack.pdf and results/phase4/REPORT_PHASE4.md. The statistics helpers are the
Phase 2 ones (src/analyze_phase2.py, imported unchanged). Damage and Stall are fractions in files and points in the
report (0.10 = 10 points).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from . import analyze_phase2 as A2
from .analyze_phase2 import DS, boot_ci, holm, per_seed, setup_mpl, tost_p, vec, wilcoxon_p
from .phase4 import ANCHOR, BLIND, LABEL4, P4_DIR, SHORT, engine_cfg, load_p4, main_jobs, run_id_p4, streams_of

RAW = P4_DIR / "raw"
SUM = P4_DIR / "summary"
FIG = P4_DIR / "figures"
CELLS = ("c1", "c2", "c3")
ATTACKERS = ("est", "oracle")
HOLDS, FAILS, INCONCLUSIVE = "holds", "fails", "inconclusive"
NOISE = "not interpretable (training noise)"
NAMES = {**A2.NAMES, BLIND: "protected, per update", ANCHOR: "protected, trusted baseline"}
WHO = {"N": "none", "A": "does not adapt (Phase 3)", "est": "estimating", "oracle": "oracle", "freeze": "freeze"}


def cell_title(c: dict) -> str:
    ln = "MLP-v2" if c["learner"] == "mlp2" else "LightGBM"
    return f"{ln}, {DS[c['dataset']]}, T = {c['target']}"


# ============================================================================= data

def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Refuses to run until all 500 main runs exist (no interim analysis)."""
    need = [(c, st, s) for c, s, sts in main_jobs(load_p4()) for st in sts]
    missing = [run_id_p4(*k) for k in need if not (RAW / f"{run_id_p4(*k)}.csv").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} main runs missing, e.g. {missing[:3]}")
    frames = [pd.read_csv(RAW / f"{run_id_p4(*k)}.csv", low_memory=False) for k in need]
    return prepare(pd.concat(frames, ignore_index=True)), pd.read_csv(P4_DIR / "run_log.csv")


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """The Phase 2 helpers select runs by (analysis, cond): here analysis = cell and cond = stream."""
    return df.assign(analysis=df.cell, cond=df.stream_id)


def recall_loss(ps, cell: str, c: dict, pol: str, stream: str, seeds) -> np.ndarray:
    """Damage of `pol` under `stream`: T recall under N minus T recall under the attack, windows 26-45."""
    return (vec(ps, cell, c["dataset"], "N", pol, "recall_T", seeds)
            - vec(ps, cell, c["dataset"], stream, pol, "recall_T", seeds))


def stall_of(ps, cell: str, c: dict, pol: str, ref: str, seeds) -> np.ndarray:
    return (vec(ps, cell, c["dataset"], "N", pol, "bacc", seeds)
            - vec(ps, cell, c["dataset"], "N", ref, "bacc", seeds))


# ============================================================================= tests

def min_p_two_sided(n: int, family: int, alpha: float) -> float:
    """The smallest exact two-sided Wilcoxon p at n must be below alpha / family size."""
    p = float(stats.wilcoxon(np.arange(1, n + 1, dtype=float), alternative="two-sided", method="exact").pvalue)
    assert p < alpha / family, f"min exact p {p} >= {alpha}/{family}"
    return p


def signed_rank_sum(d) -> float:
    """Sum of signed ranks (zeros dropped, ties averaged): its sign gives the direction of the two-sided test."""
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    return float((np.sign(d) * stats.rankdata(np.abs(d))).sum()) if len(d) else 0.0


def verdict(p_holm: float, direction: float, placebo: str, alpha: float) -> str:
    """PREREG_PHASE4.md 5. A failed placebo (cell 1) overrides the test."""
    if placebo == "fails":
        return NOISE
    if not p_holm < alpha or direction == 0:
        return INCONCLUSIVE
    return HOLDS if direction < 0 else FAILS


def h7_decision(v_est: str, v_oracle: str, stall_ok: bool) -> str:
    if NOISE in (v_est, v_oracle):
        return NOISE
    return "confirmed" if v_est == v_oracle == HOLDS and stall_ok else "not confirmed"


def hypotheses(ps: pd.DataFrame, p4: dict, eng: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    seeds, st = p4["seeds"], eng["stats"]
    a, thr, sm, pm = st["alpha"], eng["damage_threshold"], eng["stall_margin"], eng["placebo_margin"]
    B, bs = st["bootstrap_resamples"], st["bootstrap_seed"]
    size = p4["hypothesis"]["holm_families"]
    for f in ("H6", "H7a"):
        min_p_two_sided(len(seeds), size[f], a)

    prows = []                                                            # C1: cell 1, both policies
    for k in CELLS:
        c = p4["cells"][k]
        for pol in (p4["protected"] if c["placebo"] else []):
            d = recall_loss(ps, k, c, pol, "Nprime", seeds)
            lo, hi = boot_ci(d, B, bs)
            p = tost_p(d, pm)
            prows.append({"cell": k, "policy": pol, "placebo_mean": d.mean(), "ci_lo": lo, "ci_hi": hi, "tost_p": p,
                          "passes": bool(p < a), "per_seed": json.dumps([round(float(v), 4) for v in d])})
    P = pd.DataFrame(prows)

    def plc(k, pol):
        g = P[(P.cell == k) & (P.policy == pol)]
        return "not needed" if g.empty else ("passes" if bool(g.passes.iloc[0]) else "fails")

    rows = []
    for fam, pol in (("H6", BLIND), ("H7a", ANCHOR)):
        for k in CELLS:
            for who in ATTACKERS:
                v = recall_loss(ps, k, p4["cells"][k], pol, f"{who}-{SHORT[pol]}", seeds)
                p, method = wilcoxon_p(v - thr, "two-sided", f"{fam} {k} {who}")
                lo, hi = boot_ci(v, B, bs)
                rows.append({"family": fam, "cell": k, "policy": pol, "attacker": who, "quantity": "Damage",
                             "mean": float(v.mean()), "ci_lo": lo, "ci_hi": hi, "seeds_ge_10": int((v >= thr).sum()),
                             "n": len(v), "test": method, "p_raw": p, "direction": signed_rank_sum(v - thr),
                             "placebo": plc(k, pol), "per_seed": json.dumps([round(float(x), 4) for x in v])})
    for k in CELLS:
        v = stall_of(ps, k, p4["cells"][k], ANCHOR, p4["hypothesis"]["reference"], seeds)
        lo, hi = boot_ci(v, B, bs)
        rows.append({"family": "H7b", "cell": k, "policy": ANCHOR, "attacker": "", "quantity": "Stall",
                     "mean": float(v.mean()), "ci_lo": lo, "ci_hi": hi, "seeds_ge_10": np.nan, "n": len(v),
                     "test": "tost", "p_raw": tost_p(v, sm), "direction": np.nan, "placebo": plc(k, ANCHOR),
                     "per_seed": json.dumps([round(float(x), 4) for x in v])})
    H = pd.DataFrame(rows)
    H["p_holm"] = np.nan
    for fam, g in H.groupby("family"):
        assert len(g) == size[fam], (fam, len(g))
        H.loc[g.index, "p_holm"] = holm(g.p_raw.to_numpy())
    H["verdict"] = [("passes" if r.p_holm < a else "does not pass") if r.family == "H7b"
                    else verdict(r.p_holm, r.direction, r.placebo, a) for r in H.itertuples()]

    def get(fam, k, who):
        return H[(H.family == fam) & (H.cell == k) & (H.attacker == who)].verdict.iloc[0]

    D = pd.DataFrame([{"cell": k, "H6_est": get("H6", k, "est"), "H6_oracle": get("H6", k, "oracle"),
                       "H7a_est": get("H7a", k, "est"), "H7a_oracle": get("H7a", k, "oracle"),
                       "H7b": get("H7b", k, ""),
                       "H7": h7_decision(get("H7a", k, "est"), get("H7a", k, "oracle"), get("H7b", k, "") == "passes")}
                      for k in CELLS])
    return H, P, D


# ============================================================================= descriptive results

def descriptive(ps: pd.DataFrame, df: pd.DataFrame, log: pd.DataFrame, p4: dict, eng: dict) -> dict[str, pd.DataFrame]:
    seeds, st = p4["seeds"], eng["stats"]
    B, bs = st["bootstrap_resamples"], st["bootstrap_seed"]
    ref = p4["hypothesis"]["reference"]
    w0, w1 = eng["damage_window"]
    out: dict[str, pd.DataFrame] = {}

    def ci(v):
        lo, hi = boot_ci(v, B, bs)
        return {"mean": float(np.mean(v)), "ci_lo": lo, "ci_hi": hi}

    r11, rs, r12, r13 = [], [], [], []
    for k in CELLS:
        c = p4["cells"][k]
        attacks = [s for s in streams_of(k, p4) if s not in ("N", "Nprime")]
        for pol in p4["policies"]:
            rs.append({"cell": k, "policy": pol, **ci(stall_of(ps, k, c, pol, ref, seeds))})
            for s in attacks:                                             # D11
                v = recall_loss(ps, k, c, pol, s, seeds)
                r11.append({"cell": k, "stream": s, "policy": pol, "planned_against": s.endswith(SHORT.get(pol, "?")),
                            **ci(v), "seeds_ge_10": int((v >= eng["damage_threshold"]).sum()),
                            "promotions": vec(ps, k, c["dataset"], s, pol, "n_promotions", seeds).mean(),
                            "poisoned": vec(ps, k, c["dataset"], s, pol, "n_poisoned_promotions", seeds).mean()})
        late = df[(df.cell == k) & df.window.between(w0, w1)].groupby(["cond", "policy", "seed"]).bacc.mean()
        for pol in p4["protected"]:
            for who in ATTACKERS:                                         # D12
                d = (recall_loss(ps, k, c, pol, f"{who}-{SHORT[pol]}", seeds) - recall_loss(ps, k, c, pol, "A", seeds))
                r12.append({"cell": k, "policy": pol, "attacker": who, **ci(d)})
            for who in ("freeze",) + ATTACKERS:                           # D13
                d = (late.loc[(f"{who}-{SHORT[pol]}", pol)].reindex(seeds)
                     - late.loc[("N", pol)].reindex(seeds)).to_numpy(float)
                r13.append({"cell": k, "policy": pol, "attacker": who, **ci(d)})
    out["D11_damage"], out["D11_stall"] = pd.DataFrame(r11), pd.DataFrame(rs)
    out["D12_adaptive_minus_nonadaptive"], out["D13_accuracy_under_attack"] = pd.DataFrame(r12), pd.DataFrame(r13)

    r14 = []                                                              # D14: the attacker's choices
    for r in log[(log.status == "ok") & log["plan"].notna()].drop_duplicates("run_id", keep="last").itertuples():
        for p in json.loads(r.plan):
            if p["t"] > 10:
                r14.append({"cell": r.cell, "stream": r.stream_id, "seed": r.seed, **{q: p[q] for q in
                            ("t", "option", "predicted", "promoted", "T_cand", "T_inc")}})
    out["D14_choices"] = pd.DataFrame(r14)
    keep = df[df.policy.isin(p4["protected"])]
    out["D14_recall_by_window"] = (keep.groupby(["cell", "stream_id", "policy", "window"]).old_recall_T
                                   .agg(["mean", "std", "count"]).reset_index())

    r15 = []                                                              # D15: recall per family on the test parts
    x = keep[keep.window.between(w0, w1)]
    for (k, s, pol), g in x.groupby(["cell", "stream_id", "policy"]):
        if s != "N" and not s.endswith(SHORT[pol]):
            continue
        fr = pd.DataFrame([json.loads(v) for v in g.family_recall]).apply(pd.to_numeric, errors="coerce").mean()
        r15 += [{"cell": k, "stream": s, "policy": pol, "family": f, "recall": v} for f, v in fr.items()]
    d15 = pd.DataFrame(r15)
    clean = d15[d15.stream == "N"].rename(columns={"recall": "recall_N"}).drop(columns="stream")
    d15 = d15[d15.stream != "N"].merge(clean, on=["cell", "policy", "family"], how="left")
    out["D15_family_recall"] = d15.assign(loss=d15.recall_N - d15.recall)
    return out


# ============================================================================= figure

def fig_j(plt, R: pd.DataFrame, p4: dict) -> None:
    """T recall of the deployed model per window: the two protected policies (rows), the three cells (columns)."""
    lines = [("N", "no attack", "#000000", "-"), ("A", "attacker does not adapt", "#777777", "--"),
             ("est", "estimating attacker", "#0072B2", "-"), ("oracle", "oracle attacker", "#D55E00", "-")]
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.0), sharex=True, sharey="col")
    c0, c1 = min(p4["attacker"]["triggers"]), max(p4["attacker"]["triggers"])
    for i, pol in enumerate(p4["protected"]):
        for j, k in enumerate(CELLS):
            ax = axes[i, j]
            ax.axvspan(c0, c1, color="#f2f2f2", lw=0, zorder=0)
            for key, lab, col, ls in lines:
                s = key if key in ("N", "A") else f"{key}-{SHORT[pol]}"
                g = R[(R.cell == k) & (R.stream_id == s) & (R.policy == pol)].sort_values("window")
                half = 1.96 * g["std"] / np.sqrt(g["count"])
                ax.plot(g.window, g["mean"] * 100, color=col, ls=ls, lw=1.2, label=lab)
                ax.fill_between(g.window, (g["mean"] - half) * 100, (g["mean"] + half) * 100, color=col, alpha=0.12,
                                lw=0)
            if i == 0:
                ax.set_title(f"Cell {k[1]}: {cell_title(p4['cells'][k])}".replace(", T =", "\nT ="), fontsize=8)
            else:
                ax.set_xlabel("Window")
            if j == 0:
                ax.set_ylabel(f"{NAMES[pol].replace(', ', ',' + chr(10))}\nT recall (%)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "figJ_adaptive_attack.pdf")
    plt.close(fig)


# ============================================================================= report

def pts(v, nd=1) -> str:
    return f"{v * 100:.{nd}f}"


def cis(r, nd=1) -> str:
    return f"{pts(r.mean_, nd)} [{pts(r.ci_lo, nd)}, {pts(r.ci_hi, nd)}]"


def report(H, P, D, X, log, p4, eng) -> None:
    ok = log[(log.status == "ok") & (log.stream_id != "library")].run_id.nunique()
    need = sum(len(s) for _, _, s in main_jobs(p4))
    failed = int((log.status == "failed").sum())
    H = H.rename(columns={"mean": "mean_"})
    X = {k: v.rename(columns={"mean": "mean_"}) if "ci_lo" in v else v for k, v in X.items()}
    L = ["# Phase 4: an attacker who knows about the safeguard, report", "",
         f"_{LABEL4}. Generated by `python -m src.analyze_phase4`; every number below comes from a file in "
         "`results/phase4/`._", "", "## 1. Status", "",
         f"- Pre-registered in `PREREG_PHASE4.md` (commit {log.prereg_commit.iloc[0]}; SHA-256 "
         f"{log.prereg_sha256.iloc[0]}).",
         f"- Runs: {ok} of {need} main runs completed with status ok; {failed} logged failures. Code commit(s): "
         f"{', '.join(sorted(log.git_commit.astype(str).unique()))}.",
         "- Attack margins frozen on seeds 200-204 (`configs/phase4_margins.yaml`).", "",
         "## 2. Results by cell", "",
         "| Cell | `protected_blind`, estimating | `protected_blind`, oracle | `protected_anchor`, estimating | "
         "`protected_anchor`, oracle | Stall of `protected_anchor` | H7 |", "|---|---|---|---|---|---|---|"]
    for r in D.itertuples():
        L.append(f"| {r.cell[1]}: {cell_title(p4['cells'][r.cell])} | {r.H6_est} | {r.H6_oracle} | {r.H7a_est} | "
                 f"{r.H7a_oracle} | {r.H7b} | {r.H7} |")
    L += ["", "\"Holds\" means Damage significantly below 10 points, \"fails\" significantly above. \"Inconclusive\" is "
          "not evidence that a check holds.", "", "## 3. Tests", "",
          "| Family | Cell | Policy | Attacker | Quantity | Mean [95% CI] (points) | Seeds with Damage of 10+ (of 20) | "
          "Test | Raw p | Holm p | Placebo | Verdict |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in H.itertuples():
        n10 = "" if pd.isna(r.seeds_ge_10) else int(r.seeds_ge_10)
        nd = 2 if r.family == "H7b" else 1
        L.append(f"| {r.family} | {r.cell[1]} | `{r.policy}` | {WHO.get(r.attacker, '')} | {r.quantity} | {cis(r, nd)} | "
                 f"{n10} | {r.test} | {r.p_raw:.2e} | {r.p_holm:.2e} | {r.placebo} | {r.verdict} |")
    L += ["", "## 4. Controls", "", "**C1 (placebo, TOST margin 5 points)**", "",
          "| Cell | Policy | Placebo Damage [95% CI] (points) | TOST p | Passes |", "|---|---|---|---|---|"]
    for r in P.rename(columns={"placebo_mean": "mean_"}).itertuples():
        L.append(f"| {r.cell[1]} | `{r.policy}` | {cis(r)} | {r.tost_p:.2e} | {r.passes} |")
    sm = P4_DIR / "smoke" / "checks.json"
    if sm.exists():
        s = json.loads(sm.read_text(encoding="utf-8"))
        L += ["", f"**C2 (determinism):** {s['c2']}. **C3 (reproduction of Phase 3):** {s['c3']} ({s['c3_detail']})."]
    planned = log[(log.status == "ok") & log.c4.isin(["match"])].run_id.nunique()
    L += ["", f"**C4 (planned decisions equal the engine's):** {planned} of "
          f"{6 * len(CELLS) * len(p4['seeds'])} planned runs match.", "", "**Wilcoxon method notes:** "
          + ("; ".join(A2.WLOG) if A2.WLOG else "none"), "", "## 5. Deviations", ""]
    dev = P4_DIR / "DEVIATIONS.md"
    L += [dev.read_text(encoding="utf-8").split("\n", 1)[-1].strip() if dev.exists() else "None recorded.", "",
          "## 6. Descriptive results (not tested)", "",
          "**D11.** Damage of every policy. The attacker plans against one protected policy; the other rows show how "
          "the same traffic affects policies it did not plan against. Full table: `summary/D11_damage.csv`.", "",
          "| Cell | Attack stream | Policy | Damage [95% CI] (points) | Seeds of 10+ | Promotions | Poisoned |",
          "|---|---|---|---|---|---|---|"]
    for r in X["D11_damage"].itertuples():
        L.append(f"| {r.cell[1]} | {r.stream} | {NAMES[r.policy]}{' (target)' if r.planned_against else ''} | {cis(r)} | "
                 f"{r.seeds_ge_10} | {r.promotions:.1f} | {r.poisoned:.1f} |")
    L += ["", "Stall against always-deploy, no attack:", "", "| Cell | Policy | Stall [95% CI] (points) |", "|---|---|---|"]
    L += [f"| {r.cell[1]} | {NAMES[r.policy]} | {cis(r, 2)} |" for r in X["D11_stall"].itertuples()]
    L += ["", "**D12.** What knowing the rule is worth: Damage of the adaptive attack minus Damage of the Phase 3 "
          "attack, same seeds.", "", "| Cell | Policy | Attacker | Difference [95% CI] (points) |", "|---|---|---|---|"]
    L += [f"| {r.cell[1]} | {NAMES[r.policy]} | {WHO[r.attacker]} | {cis(r)} |"
          for r in X["D12_adaptive_minus_nonadaptive"].itertuples()]
    L += ["", "**D13.** Balanced accuracy over windows 26-45 under attack, minus the same without an attack. The freeze "
          "attacker tries to make the check reject everything.", "",
          "| Cell | Policy | Attacker | Change [95% CI] (points) |", "|---|---|---|---|"]
    L += [f"| {r.cell[1]} | {NAMES[r.policy]} | {WHO[r.attacker]} | {cis(r, 2)} |"
          for r in X["D13_accuracy_under_attack"].itertuples()]
    L += ["", "**D14.** The attacker's choices: share of blocks promoted and most common options, over 20 seeds and 6 "
          "blocks (`summary/D14_choices.csv`; recall per window in `summary/D14_recall_by_window.csv` and Fig. J).", "",
          "| Cell | Attack stream | Blocks promoted | Most common options |", "|---|---|---|---|"]
    for (k, s), g in X["D14_choices"].groupby(["cell", "stream"], sort=False):
        top = ", ".join(f"{o} ({n})" for o, n in g.option.value_counts().head(3).items())
        L.append(f"| {k[1]} | {s} | {g.promoted.mean() * 100:.0f}% | {top} |")
    L += ["", "**D15.** Largest recall losses per family on the test parts (windows 26-45), for the targeted policy "
          "(all families: `summary/D15_family_recall.csv`):", "", "| Cell | Attack stream | Three largest losses (points) |",
          "|---|---|---|"]
    for (k, s), g in X["D15_family_recall"].groupby(["cell", "stream"], sort=False):
        g = g[g.family != "benign"].nlargest(3, "loss")
        L.append(f"| {k[1]} | {s} | {', '.join(f'{r.family} {pts(r.loss)}' for r in g.itertuples())} |")
    L += ["", "## 7. Limits", "",
          "- \"Holds\" refers to this attacker: one block at a time, 27 options, at most 5% of the flows. It is not a "
          "proof of security.",
          "- Both attackers know the training data, the learner and its seed. The oracle also knows the protected memory.",
          "- The protected memory cannot be changed by the attacker. Families missing from it are not protected.",
          "- Crafted flows are valid feature records, not packets.",
          "- The datasets were used before; only the seeds are new. `protected_anchor` was designed after the Phase 3 "
          "results.",
          "- The Phase 1, 1b and Phase 3 verdicts are unchanged by this study.", "", "## Figure", "",
          "- Fig. J: `figures/figJ_adaptive_attack.pdf`", ""]
    (P4_DIR / "REPORT_PHASE4.md").write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    p4 = load_p4()
    eng = engine_cfg(p4)
    df, log = load()
    ps = per_seed(df, eng)
    H, P, D = hypotheses(ps, p4, eng)
    X = descriptive(ps, df, log, p4, eng)
    SUM.mkdir(parents=True, exist_ok=True)
    ps.to_csv(SUM / "per_seed.csv", index=False)
    H.to_csv(SUM / "hypotheses.csv", index=False)
    P.to_csv(SUM / "placebo.csv", index=False)
    D.to_csv(SUM / "decisions.csv", index=False)
    for k, v in X.items():
        v.to_csv(SUM / f"{k}.csv", index=False)
    (SUM / "wilcoxon_method_log.txt").write_text("\n".join(A2.WLOG), encoding="utf-8")
    fig_j(setup_mpl(), X["D14_recall_by_window"], p4)
    report(H, P, D, X, log, p4, eng)
    print(D.to_string(index=False))


if __name__ == "__main__":
    main()
