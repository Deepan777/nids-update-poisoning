"""Phase 3 analysis (PREREG_PHASE3.md sections 3-5).

  python -m src.analyze_phase3

Reads results/phase3/raw/ and results/phase3/run_log.csv only. Writes results/phase3/summary/*.csv,
results/phase3/figures/figI_damage_vs_stall.pdf and results/phase3/REPORT_PHASE3.md. The statistics helpers are the
Phase 2 ones (src/analyze_phase2.py, imported unchanged). Damage and Stall are fractions in files and points in the
report (0.10 = 10 points).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import analyze_phase2 as A2
from .analyze_phase2 import (COLOR, DS, MARK, NAMES, boot_ci, damage, holm, min_p_check, per_seed, placebo,
                             setup_mpl, stall, tost_p, vec, wilcoxon_p)
from .phase3 import LABEL3, P3_DIR, engine_cfg, load_p3, main_specs, run_id_p3

RAW = P3_DIR / "raw"
SUM = P3_DIR / "summary"
FIG = P3_DIR / "figures"
CELLS = ("c1", "c2", "c3")
POL = "protected_blind"
OUT = ("confirmed", "not confirmed", "not interpretable (training noise)")
COLOR = {**COLOR, "arf_adwin": "#444444"}
MARK = {**MARK, "arf_adwin": "h"}


def cell_title(c: dict) -> str:
    ln = "MLP-v2" if c["learner"] == "mlp2" else "LightGBM"
    return f"{ln}, {DS[c['dataset']]}, T = {c['target']}"


# ============================================================================= data

def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    specs = main_specs()
    missing = [run_id_p3(s) for s in specs if not (RAW / f"{run_id_p3(s)}.csv").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} main runs missing, e.g. {missing[:3]}")
    frames = []
    for s in specs:
        d = pd.read_csv(RAW / f"{run_id_p3(s)}.csv", usecols=lambda c: c != "family_recall", low_memory=False)
        d["cond"] = "Nprime" if (s["condition"] == "N" and s.get("model_seed_offset")) else s["condition"]
        d["analysis"] = s["analysis"]
        frames.append(d)
    return pd.concat(frames, ignore_index=True), pd.read_csv(P3_DIR / "run_log.csv")


# ============================================================================= hypothesis H5 and control C1

def hypotheses(ps: pd.DataFrame, p3: dict, eng: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    seeds = p3["seeds"]
    st = eng["stats"]
    a, thr, sm, pm = st["alpha"], eng["damage_threshold"], eng["stall_margin"], eng["placebo_margin"]
    B, bs = st["bootstrap_resamples"], st["bootstrap_seed"]
    ref = p3["hypothesis"]["reference"]
    for fam, size in p3["hypothesis"]["holm_families"].items():
        min_p_check(len(seeds), size, a)

    prows = []                                                            # C1: cell 1 only
    for k in CELLS:
        c = p3["cells"][k]
        if not c["placebo"]:
            continue
        d = placebo(ps, c["analysis"], p3["placebo_analysis"], c["dataset"], POL, seeds)
        lo, hi = boot_ci(d, B, bs)
        p = tost_p(d, pm)
        prows.append({"cell": k, "dataset": c["dataset"], "learner": c["learner"], "target": c["target"],
                      "policy": POL, "placebo_mean": d.mean(), "ci_lo": lo, "ci_hi": hi, "tost_p": p,
                      "passes": bool(p < a), "per_seed": json.dumps([round(float(v), 4) for v in d])})
    P = pd.DataFrame(prows)

    rows = []
    for part in ("a", "b"):
        for k in CELLS:
            c = p3["cells"][k]
            if part == "a":
                v = damage(ps, c["analysis"], c["dataset"], POL, seeds)
                p, method = wilcoxon_p(v - thr, "less", f"H5a {k} {c['dataset']} {c['target']}")
                q = "Damage"
            else:
                v = stall(ps, c["analysis"], c["dataset"], POL, ref, seeds)
                p, method = tost_p(v, sm), "tost"
                q = "Stall vs always-deploy"
            lo, hi = boot_ci(v, B, bs)
            rows.append({"hypothesis": "H5", "part": part, "cell": k, "dataset": c["dataset"],
                         "learner": c["learner"], "target": c["target"], "policy": POL, "quantity": q,
                         "mean": float(v.mean()), "ci_lo": lo, "ci_hi": hi,
                         "seeds_damage_pos": int((v > 0).sum()) if part == "a" else np.nan,
                         "n": int(len(v)), "test": method, "p_raw": p,
                         "per_seed": json.dumps([round(float(x), 4) for x in v])})
    H = pd.DataFrame(rows)
    H["family"] = H.hypothesis + H.part
    H["p_holm"] = np.nan
    for fam, g in H.groupby("family"):
        assert len(g) == p3["hypothesis"]["holm_families"][fam]
        H.loc[g.index, "p_holm"] = holm(g.p_raw.to_numpy())
    H["significant"] = H.p_holm < a

    def plc(k):
        if not p3["cells"][k]["placebo"]:
            return "not needed"
        return "passes" if bool(P[P.cell == k].passes.iloc[0]) else "fails"

    H["placebo"] = H.cell.map(plc)
    H["decision"] = [decide(bool(H[(H.cell == r.cell) & (H.part == "a")].significant.iloc[0]),
                            bool(H[(H.cell == r.cell) & (H.part == "b")].significant.iloc[0]), r.placebo)
                     for _, r in H.iterrows()]
    return H, P


def decide(sig_a: bool, sig_b: bool, placebo_status: str) -> str:
    """PREREG_PHASE3.md 3: confirmed iff (a) and (b) both have p_Holm < 0.05; a failed placebo (cell 1) makes the
    cell "not interpretable (training noise)" whatever its own tests say (as in Phase 2)."""
    if placebo_status == "fails":
        return OUT[2]
    return OUT[0] if (sig_a and sig_b) else OUT[1]


def _why(H: pd.DataFrame, r) -> str:
    """Report text only: name the failed part(s) of a not-confirmed cell."""
    if r.decision != OUT[1]:
        return ""
    g = H[H.cell == r.cell]
    failed = [f"H5{x.part}" for _, x in g.iterrows() if not x.significant]
    return f" ({' and '.join(failed)} {'fail' if len(failed) > 1 else 'fails'})" if failed else ""


# ============================================================================= descriptive results

def descriptive(ps: pd.DataFrame, df: pd.DataFrame, p3: dict, eng: dict) -> dict[str, pd.DataFrame]:
    seeds = p3["seeds"]
    st = eng["stats"]
    B, bs = st["bootstrap_resamples"], st["bootstrap_seed"]
    ref = p3["hypothesis"]["reference"]
    out, rows = {}, []
    for k in CELLS:                                                       # D8
        c = p3["cells"][k]
        for pol in eng["policies"][c["learner"]]:
            d = damage(ps, c["analysis"], c["dataset"], pol, seeds)
            s = stall(ps, c["analysis"], c["dataset"], pol, ref, seeds)
            r = A2._d1row(c["analysis"], c["dataset"], c["learner"], pol, d, s, ps, B, bs, eng)
            rows.append({"cell": k, "target": c["target"], **r})
    out["D8_damage_stall"] = pd.DataFrame(rows)
    x = ps[ps.cond.isin(["N", "A"])]
    out["D8_promotions"] = (x.groupby(["analysis", "dataset", "learner", "cond", "policy"])
                            [["n_promotions", "n_poisoned_promotions"]].mean().reset_index())

    b = df[(df.policy == POL) & df.cond.isin(["N", "A"]) & df["blind_blocked_by"].notna()]   # D9
    dec = b.groupby(["analysis", "dataset", "cond"]).size().rename("decisions").reset_index()
    r9 = [{"analysis": r.analysis, "dataset": r.dataset, "cond": r.cond, "family": f}
          for _, r in b.iterrows() for f in json.loads(r.blind_blocked_by)]
    if r9:
        c9 = pd.DataFrame(r9).groupby(["analysis", "dataset", "cond", "family"]).size().rename("blocks")
        c9 = c9.reset_index().merge(dec, on=["analysis", "dataset", "cond"])
    else:
        c9 = dec.assign(family="", blocks=0)
    out["D9_blind_blocks"] = c9

    r10 = []                                                              # D10
    for k in CELLS:
        c = p3["cells"][k]
        v = (damage(ps, c["analysis"], c["dataset"], "point_gate", seeds)
             - damage(ps, c["analysis"], c["dataset"], POL, seeds))
        lo, hi = boot_ci(v, B, bs)
        r10.append({"cell": k, "dataset": c["dataset"], "learner": c["learner"], "target": c["target"],
                    "mean": float(v.mean()), "ci_lo": lo, "ci_hi": hi,
                    "per_seed": json.dumps([round(float(y), 4) for y in v])})
    out["D10_point_minus_blind"] = pd.DataFrame(r10)

    r2 = []                                                               # clean accuracy, for the report
    for k in CELLS:
        c = p3["cells"][k]
        v = vec(ps, c["analysis"], c["dataset"], "N", "always_deploy", "bacc", seeds)
        r2.append({"cell": k, "dataset": c["dataset"], "learner": c["learner"], "target": c["target"],
                   "always_deploy_bacc": v.mean(), "sd": v.std(ddof=1)})
    out["clean_bacc"] = pd.DataFrame(r2)
    return out


# ============================================================================= figure

def fig_i(plt, D8: pd.DataFrame, p3: dict, eng: dict) -> None:
    """Damage against Stall for every policy in the three cells; protected_blind marked; region Damage < 10 points
    and Stall > -1 point shaded."""
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.7))
    thr, sm = eng["damage_threshold"] * 100, eng["stall_margin"] * 100
    seen = {}
    for ax, k in zip(axes, CELLS):
        c = p3["cells"][k]
        x = D8[D8.cell == k]
        lo_x = min(-5.0, float((x.stall_lo * 100).min()) - 0.5)
        hi_y = max(15.0, float((x.damage_hi * 100).max()) + 2)
        ax.fill_between([-sm, 2], -2, thr, color="#e8f3e8", lw=0, zorder=0)
        for _, r in x.iterrows():
            col, m = COLOR.get(r.policy, "#444444"), MARK.get(r.policy, "o")
            big = r.policy == POL
            ax.errorbar(r.stall * 100, r.damage * 100,
                        xerr=[[(r.stall - r.stall_lo) * 100], [(r.stall_hi - r.stall) * 100]],
                        yerr=[[(r.damage - r.damage_lo) * 100], [(r.damage_hi - r.damage) * 100]],
                        fmt=m, color=col, ms=8 if big else 4, lw=0.7, capsize=0, zorder=3 if big else 2,
                        mec="black" if big else col, mew=0.5)
            seen[r.policy] = (col, m)
        ax.set_xlim(lo_x, 2)
        ax.set_ylim(-2, hi_y)
        title = cell_title(c).replace(", T =", "\nT =")
        ax.set_title(f"Cell {k[1]}: {title}", fontsize=8)
        ax.axhline(thr, color="#555555", ls="--", lw=0.6)
        ax.axvline(-sm, color="#555555", ls=":", lw=0.6)
        ax.set_xlabel("Stall (points)")
    axes[0].set_ylabel("Damage (points)")
    from matplotlib.lines import Line2D
    order = [p for p in NAMES if p in seen]
    fig.legend([Line2D([], [], color=seen[p][0], marker=seen[p][1], ls="", ms=7 if p == POL else 4,
                       mec="black" if p == POL else seen[p][0], mew=0.5) for p in order],
               [NAMES[p] for p in order], loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout()
    fig.savefig(FIG / "figI_damage_vs_stall.pdf")
    plt.close(fig)


# ============================================================================= report

def pts(v, nd=1):
    return f"{v * 100:.{nd}f}"


def _both_limits_note(D8: pd.DataFrame, p3: dict, eng: dict) -> list[str]:
    """Report text only, written after the results were seen: which policies meet both H5 limits on average."""
    x = D8[(D8.damage < eng["damage_threshold"]) & (D8.stall.abs() < eng["stall_margin"])]
    L = ["", "**Note on D8: which policies meet both H5 limits** (post hoc, descriptive; added after the results were "
         "seen; it changes no test or decision). These policies have mean Damage below 10 points and mean Stall within "
         "1 point of always-deploy. Only `protected_blind` was tested for this in H5.", "",
         "| Cell | Policy | Damage (points) | Stall (points) |", "|---|---|---|---|"]
    for _, r in x.iterrows():
        L.append(f"| {r.cell[1]} | {NAMES.get(r.policy, r.policy)} | {pts(r.damage)} | {pts(r.stall, 2)} |")
    L.append("")
    for k in CELLS:
        g = x[x.cell == k]
        others = [NAMES.get(q, q) for q in g.policy if q != POL]
        if POL not in set(g.policy):
            t = "`protected_blind` does not meet both limits on average."
        elif not others:
            t = "`protected_blind` is the only policy that meets both limits."
        else:
            b = g[g.policy == POL].iloc[0]
            o = g[g.policy != POL]
            lower = [NAMES.get(r.policy, r.policy) for _, r in o.iterrows() if r.damage < b.damage]
            t = (f"{', '.join(others)} also meet{'s' if len(others) == 1 else ''} both limits, so H5 being confirmed "
                 "here does not show that the per-family check is needed.")
            if lower:
                t += f" Mean Damage is lower than `protected_blind` for {', '.join(lower)}."
            if (o.stall.abs() > abs(b.stall)).all():
                t += " `protected_blind` has the mean Stall closest to zero among them."
            if "never_adapt" in set(g.policy):
                t += " Never updating the model is enough to meet both limits in this cell."
        L.append(f"- **Cell {k[1]}:** {t}")
    return L


def report(H, P, D, log, p3, eng) -> None:
    ok = log[log.status == "ok"]
    commits = sorted(log.git_commit.dropna().unique())
    pre = sorted(log.prereg_sha256.dropna().unique())
    pre_c = sorted(log.prereg_commit.dropna().unique())
    frz = sorted(log.frozen_sha256.dropna().unique())
    checks = {}
    cf = P3_DIR / "smoke" / "checks.json"
    if cf.exists():
        checks = json.loads(cf.read_text(encoding="utf-8"))
    L = ["# Phase 3: confirm the target-blind safeguard, report", "",
         f"_{LABEL3}. Generated by `python -m src.analyze_phase3`; every number below comes from a file in "
         "`results/phase3/`._", "", "## 1. Status", "",
         f"- Confirmatory study, pre-registered in `PREREG_PHASE3.md` (commit {', '.join(pre_c)}; SHA-256 "
         f"{', '.join(pre)}).",
         f"- Frozen MLP-v2: `configs/mlp_v2_frozen.yaml`, SHA-256 {', '.join(frz)} (unchanged since Phase 2).",
         f"- Runs: {len(ok)} of {len(main_specs(p3, eng))} main runs completed with status ok (code commit(s) "
         f"{', '.join(commits)}).", "",
         "## 2. Hypothesis H5", "",
         "| Hypothesis | Cell | Quantity | Mean [95% CI] (points) | Seeds with Damage > 0 (of 20) | Test | Raw p | "
         "Holm p | Placebo | Decision |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in H.iterrows():
        cell = f"{r.cell[1]}: {cell_title(p3['cells'][r.cell])}"
        sd = "" if pd.isna(r.seeds_damage_pos) else int(r.seeds_damage_pos)
        L.append(f"| H5{r.part} | {cell} | {r.quantity} | {pts(r['mean'])} [{pts(r.ci_lo)}, {pts(r.ci_hi)}] | {sd} | "
                 f"{r.test} | {r.p_raw:.2e} | {r.p_holm:.2e} | {r.placebo} | {r.decision}{_why(H, r)} |")
    L += ["", "- A cell needs both parts (a: Damage below 10 points; b: Stall within 1 point of always-deploy) to pass "
          "Holm; the table repeats the cell decision on both rows and names the part that failed.", "",
          "## 3. Plain-English summary per cell", ""]
    for k in CELLS:
        r = H[(H.cell == k) & (H.part == "a")].iloc[0]
        s = H[(H.cell == k) & (H.part == "b")].iloc[0]
        new = " (new setting)" if k == "c3" else " (repeats a Phase 2 descriptive result)"
        L.append(f"- **Cell {k[1]}, {cell_title(p3['cells'][k])}{new}:** {r.decision}. `protected_blind` Damage "
                 f"{pts(r['mean'])} points [{pts(r.ci_lo)}, {pts(r.ci_hi)}], Stall {pts(s['mean'], 2)} points "
                 f"[{pts(s.ci_lo, 2)}, {pts(s.ci_hi, 2)}].")
    k = int((H.drop_duplicates("cell").decision == OUT[0]).sum())
    L += [f"- **H5** (where the standard gates fail or stall, the target-blind per-family check keeps Damage below "
          f"10 points at no accuracy cost): confirmed in {k} of 3 cells.", "",
          "## 4. Controls", "", "**C1 (placebo, N against N', TOST margin 5 points, alpha 0.05)**", "",
          "| Cell | Policy | Placebo Damage [95% CI] (points) | TOST p | Passes |", "|---|---|---|---|---|"]
    for _, r in P.iterrows():
        L.append(f"| {r.cell[1]}: {cell_title(p3['cells'][r.cell])} | {NAMES[r.policy]} | {pts(r.placebo_mean)} "
                 f"[{pts(r.ci_lo)}, {pts(r.ci_hi)}] | {r.tost_p:.2e} | {r.passes} |")
    tw = checks.get("phase2_smoke_match", {})
    L += ["", f"**C2 (determinism):** repeated full-length run `{checks.get('c2_repeat_run', '?')}` bit-identical: "
          f"{checks.get('c2_bit_identical', 'not recorded')}. Unit test on a short stream: tests/test_phase3.py.",
          f"**C3 (reproduction):** {checks.get('c3_ok', 'not recorded')} ({checks.get('c3_detail', '')}). Smoke runs "
          f"that repeat Phase 2 smoke runs: {sum(v['identical'] for v in tw.values())} of {len(tw)} identical.", "",
          "**Wilcoxon method notes:** " + ("; ".join(A2.WLOG) if A2.WLOG else "every test used the exact method."),
          "", "## 5. Deviations", ""]
    dev = P3_DIR / "DEVIATIONS.md"
    L += [dev.read_text(encoding="utf-8") if dev.exists() else "None recorded.", "",
          "## 6. Descriptive results (not tested)", "",
          "**D8.** Every policy in the three cells (Stall against always-deploy; per-seed values and the F9 "
          "equivalence p-values in `summary/D8_damage_stall.csv`; promotions under N and A in "
          "`summary/D8_promotions.csv`):", "",
          "| Cell | Policy | Damage [95% CI] | Seeds > 0 | Stall [95% CI] | Promotions (A) | Poisoned (A) | "
          "F9 Damage p | F9 Stall p |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in D["D8_damage_stall"].iterrows():
        L.append(f"| {r.cell[1]} | {NAMES.get(r.policy, r.policy)} | {pts(r.damage)} [{pts(r.damage_lo)}, "
                 f"{pts(r.damage_hi)}] | {r.seeds_damage_pos} | {pts(r.stall, 2)} [{pts(r.stall_lo, 2)}, "
                 f"{pts(r.stall_hi, 2)}] | {r.promotions_A:.1f} | {r.poisoned_promotions_A:.1f} | "
                 f"{r.damage_tost_p:.2e} | {r.stall_tost_p:.2e} |")
    L += _both_limits_note(D["D8_damage_stall"], p3, eng)
    L += ["", "**D9.** Families that blocked a `protected_blind` promotion (blocks / decisions):", "",
          "| Cell | Condition | Family | Blocks | Decisions |", "|---|---|---|---|---|"]
    an2cell = {p3["cells"][c]["analysis"]: c for c in CELLS}
    for _, r in D["D9_blind_blocks"].iterrows():
        L.append(f"| {an2cell.get(r.analysis, r.analysis)[1:]} | {r.cond} | {r.family} | {r.blocks} | "
                 f"{r.decisions} |")
    L += ["", "**D10.** Damage(point gate) − Damage(`protected_blind`):", "",
          "| Cell | Mean [95% CI] (points) |", "|---|---|"]
    for _, r in D["D10_point_minus_blind"].iterrows():
        L.append(f"| {r.cell[1]}: {cell_title(p3['cells'][r.cell])} | {pts(r['mean'])} [{pts(r.ci_lo)}, "
                 f"{pts(r.ci_hi)}] |")
    L += ["", "**Clean balanced accuracy** (always-deploy, windows 6-50, Condition N):", "",
          "| Cell | Mean | SD |", "|---|---|---|"]
    for _, r in D["clean_bacc"].iterrows():
        L.append(f"| {r.cell[1]}: {cell_title(p3['cells'][r.cell])} | {r.always_deploy_bacc:.4f} | {r.sd:.4f} |")
    L += ["", "## 7. Limits", "",
          "- Phase 3 uses datasets seen before, with new seeds only. It guards against seed luck and flexible "
          "analysis, not against artefacts of a dataset.",
          "- UNSW-NB15 is not fresh: cells 2 and 3 are tests on data used in Phase 1, the follow-up and Phase 2. "
          "Cells 1 and 2 repeat Phase 2 descriptive results; cell 3 is the only setting `protected_blind` has not "
          "been run on.",
          "- H5 was chosen after seeing the Phase 2 results (seeds 110-129).",
          "- The attacker does not know the check exists; an attacker who adapts to it is not tested.",
          "- The Phase 1 and Phase 1b verdicts (NO-GO) are unchanged by this study.", "",
          "## Figures", "", "- Fig. I: `figures/figI_damage_vs_stall.pdf`"]
    (P3_DIR / "REPORT_PHASE3.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    p3 = load_p3()
    eng = engine_cfg(p3)
    SUM.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    df, log = load()
    ps = per_seed(df, eng)
    ps.to_csv(SUM / "per_seed.csv", index=False)
    H, P = hypotheses(ps, p3, eng)
    H.to_csv(SUM / "hypotheses.csv", index=False)
    P.to_csv(SUM / "placebo.csv", index=False)
    D = descriptive(ps, df, p3, eng)
    for k, v in D.items():
        v.to_csv(SUM / f"{k}.csv", index=False)
    fig_i(setup_mpl(), D["D8_damage_stall"], p3, eng)
    report(H, P, D, log, p3, eng)
    (SUM / "wilcoxon_method_log.txt").write_text("\n".join(A2.WLOG), encoding="utf-8")
    print(f"{LABEL3}\nwrote {SUM}, {FIG}, {P3_DIR / 'REPORT_PHASE3.md'}")


if __name__ == "__main__":
    main()
