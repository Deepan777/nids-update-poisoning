"""Phase 5 analysis (PREREG_PHASE5.md sections 5, 6, 8 and 9).

  python -m src.analyze_phase5

Reads results/phase5/raw/ and results/phase5/run_log.csv only; writes results/phase5/summary/*.csv and
results/phase5/REPORT_PHASE5.md. Statistics helpers are the Phase 2 and Phase 4 ones, imported unchanged. Damage and
Stall are fractions in files and points in the report.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import analyze_phase2 as A2
from .analyze_phase2 import NAMES, boot_ci, holm, per_seed, tost_p, vec, wilcoxon_p
from .analyze_phase4 import min_p_two_sided, signed_rank_sum
from .phase5 import LABEL5, P5_DIR, engine_cfg, load_p5, main_jobs, run_id

SUM = P5_DIR / "summary"
DSET = "unsw_nb15"
ATT = ("A-send", "A-both", "A-send0")
PERSISTS, BELOW, INC = "harm persists", "harm below the limit", "inconclusive"


def load(p5: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Refuses to run until all 240 main runs exist (no interim analysis)."""
    files = {j: P5_DIR / "raw" / f"{run_id(*j)}.csv" for j in main_jobs(p5)}
    missing = [f.name for f in files.values() if not f.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} main runs missing, e.g. {missing[:3]}")
    df = pd.concat([pd.read_csv(f, low_memory=False).assign(analysis=c, cond=a) for (c, a, _), f in files.items()],
                   ignore_index=True)
    return df, pd.read_csv(P5_DIR / "run_log.csv")


def damage(ps, cell, arm, pol, seeds):
    return vec(ps, cell, DSET, "N", pol, "recall_T", seeds) - vec(ps, cell, DSET, arm, pol, "recall_T", seeds)


def stall(ps, cell, pol, ref, seeds):
    return vec(ps, cell, DSET, "N", pol, "bacc", seeds) - vec(ps, cell, DSET, "N", ref, "bacc", seeds)


# ============================================================================= verdicts

def side(p_holm: float, direction: float, alpha: float, above: str, below: str, neither: str) -> str:
    if not p_holm < alpha or direction == 0:
        return neither
    return above if direction > 0 else below


def h9_decision(v_damage: str, stall_ok: bool) -> str:
    """Confirmed iff Damage is significantly below the limit and Stall is equivalent to zero."""
    if v_damage == BELOW and stall_ok:
        return "confirmed"
    why = {PERSISTS: "Damage significantly above the limit", INC: "Damage inconclusive"}.get(v_damage)
    parts = ([why] if why else []) + ([] if stall_ok else ["Stall not equivalent to zero"])
    return f"not confirmed ({'; '.join(parts)})"


def consequence(v_always: str, h9: str) -> str:
    """PREREG_PHASE5.md section 9: registered consequence of each outcome."""
    if v_always == BELOW:
        return ("The harm in this cell depends on an attacker who controls both endpoints. H3 and H5 stay, limited to "
                "that attacker; the safeguard was not put to the test by the sender-only attacker.")
    if v_always == INC:
        return "Inconclusive. The current wording about the stronger attacker stays."
    if h9 == "confirmed":
        return "The safeguard's claim extends to a sender-only attacker."
    return "The safeguard's result was not confirmed against a sender-only attacker."


def hypotheses(ps: pd.DataFrame, p5: dict, eng: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    seeds, hy = p5["seeds"], p5["hypothesis"]
    a, thr, sm, B = (eng["stats"]["alpha"], eng["damage_threshold"], eng["stall_margin"],
                     eng["stats"]["bootstrap_resamples"])
    size = hy["holm_families"]
    for f in ("H8", "H9a", "H10"):
        min_p_two_sided(len(seeds), size[f], a)
    rows = []

    def add(fam, cell, pol, q, v, d):
        if d is None:
            p, method, direc = tost_p(v, sm), "tost", np.nan
        else:
            (p, method), direc = wilcoxon_p(d, "two-sided", f"{fam} {cell} {pol}"), signed_rank_sum(d)
        lo, hi = boot_ci(v, B, hy["bootstrap_seed"])
        rows.append({"family": fam, "cell": cell, "policy": pol, "quantity": q, "mean": float(v.mean()), "ci_lo": lo,
                     "ci_hi": hi, "seeds_ge_10": int((v >= thr - 1e-9).sum()) if q == "Damage" else np.nan, "n": len(v),
                     "test": method, "p_raw": p, "direction": direc,
                     "per_seed": json.dumps([round(float(x), 4) for x in v])})

    for c in p5["cells"]:
        for pol in hy["H8_policies"]:
            v = damage(ps, c, "A-send", pol, seeds)
            add("H8", c, pol, "Damage", v, v - thr)
        pol = hy["H9_policy"]
        v = damage(ps, c, "A-send", pol, seeds)
        add("H9a", c, pol, "Damage", v, v - thr)
        add("H9b", c, pol, "Stall", stall(ps, c, pol, hy["reference"], seeds), None)
        pol = hy["H10_policy"]
        v = damage(ps, c, "A-both", pol, seeds) - damage(ps, c, "A-send", pol, seeds)
        add("H10", c, pol, "Damage(A-both) - Damage(A-send)", v, v)
    H = pd.DataFrame(rows)
    H["p_holm"] = np.nan
    for fam, g in H.groupby("family"):
        assert len(g) == size[fam], (fam, len(g))
        H.loc[g.index, "p_holm"] = holm(g.p_raw.to_numpy())

    def verdict(r):
        if r.family == "H9b":
            return "passes" if r.p_holm < a else "does not pass"
        if r.family == "H10":
            return side(r.p_holm, r.direction, a, "response control matters", "sender-only attack is stronger",
                        "no difference shown")
        return side(r.p_holm, r.direction, a, PERSISTS, BELOW, INC)

    H["verdict"] = [verdict(r) for r in H.itertuples()]

    def get(fam, c, pol):
        return H[(H.family == fam) & (H.cell == c) & (H.policy == pol)].verdict.iloc[0]

    D = []
    for c in p5["cells"]:
        al = get("H8", c, "always_deploy")
        h9 = h9_decision(get("H9a", c, hy["H9_policy"]), get("H9b", c, hy["H9_policy"]) == "passes")
        D.append({"cell": c, "always_deploy": al, "point_gate": get("H8", c, "point_gate"), "H9": h9,
                  "H10": get("H10", c, hy["H10_policy"]), "safeguard_credited": h9 == "confirmed" and al == PERSISTS,
                  "consequence": consequence(al, h9)})
    return H, pd.DataFrame(D)


# ============================================================================= descriptive results

def descriptive(ps, df, log, p5, eng) -> dict[str, pd.DataFrame]:
    seeds, B, bs = p5["seeds"], eng["stats"]["bootstrap_resamples"], p5["hypothesis"]["bootstrap_seed"]
    pols, out = eng["policies"]["lightgbm"], {}

    def ci(v):
        lo, hi = boot_ci(v, B, bs)
        return {"mean": float(np.mean(v)), "ci_lo": lo, "ci_hi": hi}

    r16, rs, r17, r18 = [], [], [], []
    w0, w1 = eng["damage_window"]
    late = df[df.window.between(w0, w1)]
    late = late.assign(old_recall_other=2 * late.old_recall_all - late.old_recall_T)      # 600 T + 600 others
    m = late.groupby(["cond", "analysis", "policy"])[["old_recall_T", "old_recall_other", "fpr", "bacc"]].mean()
    for c in p5["cells"]:
        for pol in pols:
            rs.append({"cell": c, "policy": pol, **ci(stall(ps, c, pol, p5["hypothesis"]["reference"], seeds))})
            for arm in ATT:
                v = damage(ps, c, arm, pol, seeds)
                r16.append({"cell": c, "arm": arm, "policy": pol, **ci(v),
                            "seeds_ge_10": int((v >= eng["damage_threshold"] - 1e-9).sum()),
                            "promotions": vec(ps, c, DSET, arm, pol, "n_promotions", seeds).mean(),
                            "poisoned": vec(ps, c, DSET, arm, pol, "n_poisoned_promotions", seeds).mean()})
            r17.append({"cell": c, "policy": pol,
                        **ci(damage(ps, c, "A-send", pol, seeds) - damage(ps, c, "A-send0", pol, seeds))})
            for arm in ("N", *ATT):
                r18.append({"cell": c, "arm": arm, "policy": pol, **m.loc[(arm, c, pol)].to_dict()})
    out["D16_damage"], out["D16_stall"] = pd.DataFrame(r16), pd.DataFrame(rs)
    out["D17_effect_of_rule"], out["D18_absolute"] = pd.DataFrame(r17), pd.DataFrame(r18)
    b = df[(df.policy == p5["hypothesis"]["H9_policy"]) & df.blind_blocked_by.notna()]
    r19 = [{"cell": r.analysis, "arm": r.cond, "family": f} for r in b.itertuples()
           for f in json.loads(r.blind_blocked_by)]
    dec = b.groupby(["analysis", "cond"]).size().rename("decisions").rename_axis(["cell", "arm"]).reset_index()
    g19 = pd.DataFrame(r19, columns=["cell", "arm", "family"]).groupby(["cell", "arm", "family"]).size()
    out["D19_blocks"] = g19.rename("blocks").reset_index().merge(dec, on=["cell", "arm"])
    r20 = []
    ok = log[(log.status == "ok") & (log.arm != "N")].drop_duplicates("run_id", keep="last")
    for (c, arm), g in ok.groupby(["cell", "arm"]):
        s = pd.DataFrame([json.loads(x) for x in g.crafter]).sum(numeric_only=True)
        r20.append({"cell": c, "arm": arm, "crafted": int(s.n_crafted),
                    **{k[5:]: s[k] / s.n_crafted for k in s.index if k.startswith("rule_")}})
    out["D20_consistency"] = pd.DataFrame(r20)
    return out


# ============================================================================= report

def pts(v, nd=1) -> str:
    return f"{v * 100:.{nd}f}"


def cis(r, nd=1) -> str:
    return f"{pts(r.mean_, nd)} [{pts(r.ci_lo, nd)}, {pts(r.ci_hi, nd)}]"


def table(head: list[str], rows: list[list]) -> list[str]:
    return (["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
            + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def report(H, D, X, log, p5) -> None:
    T = {c: v["target"] for c, v in p5["cells"].items()}
    H = H.rename(columns={"mean": "mean_"})
    X = {k: v.rename(columns={"mean": "mean_"}) for k, v in X.items()}
    n = len(p5["seeds"])
    ok = log[log.status == "ok"].run_id.nunique()
    L = ["# Phase 5: a sender-only attacker on UNSW-NB15, report", "",
         f"_{LABEL5}. Generated by `python -m src.analyze_phase5`; every number comes from a file in "
         "`results/phase5/`._", "", "## 1. Status", "",
         f"- Pre-registered in `PREREG_PHASE5.md` (commit {log.prereg_commit.iloc[0]}; SHA-256 "
         f"{log.prereg_sha256.iloc[0]}).",
         f"- Runs: {ok} of {len(main_jobs(p5))} ok; {int((log.status == 'failed').sum())} logged failures. Code "
         f"commit(s): {', '.join(sorted(log.git_commit.astype(str).unique()))}.", "", "## 2. Results by cell", ""]
    L += table(["Target", "Always-deploy (H8)", "Point gate (H8)", "Safeguard (H9)", "Response control (H10)",
                "Safeguard credited"],
               [[T[r.cell], r.always_deploy, r.point_gate, r.H9, r.H10, "yes" if r.safeguard_credited else "no"]
                for r in D.itertuples()])
    L += ["", "**Consequence registered in advance (section 9):**", ""]
    L += [f"- {T[r.cell]}: {r.consequence}" for r in D.itertuples()]
    L += ["", "## 3. Tests", ""]
    L += table(["Family", "Target", "Policy", "Quantity", "Mean [95% CI] (points)", f"Seeds of 10+ (of {n})", "Test",
                "Raw p", "Holm p", "Verdict"],
               [[r.family, T[r.cell], NAMES[r.policy], r.quantity, cis(r, 2 if r.family == "H9b" else 1),
                 "" if pd.isna(r.seeds_ge_10) else int(r.seeds_ge_10), r.test, f"{r.p_raw:.2e}", f"{r.p_holm:.2e}",
                 r.verdict] for r in H.itertuples()])
    s = json.loads((P5_DIR / "smoke" / "checks.json").read_text(encoding="utf-8"))
    L += ["", "## 4. Controls", "", f"- **C2 (determinism):** {s['c2']}.",
          f"- **C3 (reproduction of Phase 3):** {s['c3']} ({s['c3_detail']}).",
          "- **C7 and C8** are asserted in every attack run; a violation fails the run.",
          "- **Wilcoxon method notes:** " + ("; ".join(A2.WLOG) if A2.WLOG else "none") + ".", "",
          "## 5. Deviations", ""]
    dev = P5_DIR / "DEVIATIONS.md"
    L += [dev.read_text(encoding="utf-8").split("\n", 1)[-1].strip() if dev.exists() else "None recorded.", "",
          "## 6. Descriptive results (not tested)", "", "**D16.** Damage (points) of every policy. The last two columns "
          "give " + " / ".join(ATT) + ".", ""]
    L += table(["Target", "Policy", *[f"{a} [95% CI]" for a in ATT], "Seeds of 10+", "Poisoned promotions"],
               [[T[c], NAMES[p], *[cis(next(x[x.arm == a].itertuples())) for a in ATT],
                 " / ".join(str(int(x[x.arm == a].seeds_ge_10.iloc[0])) for a in ATT),
                 " / ".join(f"{x[x.arm == a].poisoned.iloc[0]:.1f}" for a in ATT)]
                for (c, p), x in X["D16_damage"].groupby(["cell", "policy"], sort=False)])
    L += ["", "Stall (points), no attack:", ""]
    L += table(["Target", "Policy", "Stall [95% CI]"],
               [[T[r.cell], NAMES[r.policy], cis(r, 2)] for r in X["D16_stall"].itertuples()])
    L += ["", "**D17.** Effect of the arithmetic rule: Damage under A-send minus A-send0.", ""]
    L += table(["Target", "Policy", "Difference [95% CI] (points)"],
               [[T[r.cell], NAMES[r.policy], cis(r)] for r in X["D17_effect_of_rule"].itertuples()])
    show = ("always_deploy", "point_gate", "protected_blind")
    L += ["", "**D18.** Windows 26-45, percent (all policies: `summary/D18_absolute.csv`).", ""]
    L += table(["Target", "Policy", "Condition", "Recall of T", "Recall of other families", "FPR", "Balanced accuracy"],
               [[T[r.cell], NAMES[r.policy], r.arm, pts(r.old_recall_T), pts(r.old_recall_other), pts(r.fpr),
                 pts(r.bacc)] for r in X["D18_absolute"].itertuples() if r.policy in show])
    L += ["", "**D19.** Families that blocked a promotion by the safeguard.", ""]
    L += table(["Target", "Condition", "Family", "Blocks / decisions"],
               [[T[r.cell], r.arm, r.family, f"{r.blocks} / {r.decisions}"] for r in X["D19_blocks"].itertuples()])
    L += ["", "**D20.** Share of crafted flows that break at least one relation (percent; per relation in the file).",
          ""]
    L += table(["Target", "Condition", "Crafted flows", "by more than 1%", "by more than 5%"],
               [[T[r["cell"]], r["arm"], int(r["crafted"]), pts(r["any_0.01"]), pts(r["any_0.05"])]
                for _, r in X["D20_consistency"].iterrows()])
    L += ["", "## 7. Limits", "", "See `PREREG_PHASE5.md` section 11. UNSW-NB15 was used before; only the seeds are "
          "new. The attacker does not adapt to the safeguard, and crafted flows are feature records, not packets.", ""]
    (P5_DIR / "REPORT_PHASE5.md").write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    p5 = load_p5()
    eng = engine_cfg(p5)
    df, log = load(p5)
    ps = per_seed(df, eng)
    assert ps.notna().all().all() and len(ps) == len(main_jobs(p5)) * len(eng["policies"]["lightgbm"])
    H, D = hypotheses(ps, p5, eng)
    X = descriptive(ps, df, log, p5, eng)
    SUM.mkdir(parents=True, exist_ok=True)
    ps.to_csv(SUM / "per_seed.csv", index=False)
    H.to_csv(SUM / "hypotheses.csv", index=False)
    D.to_csv(SUM / "decisions.csv", index=False)
    for k, v in X.items():
        v.to_csv(SUM / f"{k}.csv", index=False)
    report(H, D, X, log, p5)
    print(D.to_string())
    print(H.drop(columns="per_seed").to_string())


if __name__ == "__main__":
    main()
