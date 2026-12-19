"""Phase 2 analysis (PREREG_PHASE2.md sections 3, 4, 6, 7, 11).

  python -m src.analyze_phase2

Reads results/phase2/raw/ and results/phase2/run_log.csv only. Writes results/phase2/summary/*.csv,
results/phase2/figures/fig{G,H}_*.pdf and results/phase2/REPORT_PHASE2.md. Damage and Stall are fractions in
files and points in the report (0.10 = 10 points).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from .data import ROOT
from .phase2 import LABEL, P2_DIR, load_p2, run_id_p2, stage_b_specs

RAW = P2_DIR / "raw"
SUM = P2_DIR / "summary"
FIG = P2_DIR / "figures"
GATES = ["point_gate", "strict_gate", "atc_gate", "doc_gate", "resdare_commit"]
DS = {"cse_cic_ids2018": "CSE-CIC-IDS2018", "edge_iiotset": "Edge-IIoTset", "unsw_nb15": "UNSW-NB15"}
NAMES = {"never_adapt": "never-adapt", "always_deploy": "always-deploy", "point_gate": "point", "strict_gate": "strict",
         "atc_gate": "ATC", "doc_gate": "DoC", "resdare_commit": "RES-DARE", "ddm_retrain": "DDM",
         "adwin_retrain": "ADWIN", "arf_adwin": "ARF-ADWIN", "protected_blind": "protected (target-blind)",
         "protected": "protected (target-aware oracle)", "ungated": "ungated"}
COLOR = {"always_deploy": "#000000", "never_adapt": "#999999", "point_gate": "#E69F00", "strict_gate": "#56B4E9",
         "atc_gate": "#009E73", "doc_gate": "#CC79A7", "resdare_commit": "#0072B2", "protected": "#D55E00",
         "protected_blind": "#882255", "ungated": "#000000", "ddm_retrain": "#777777", "adwin_retrain": "#BBBBBB"}
MARK = {"always_deploy": "x", "never_adapt": "_", "point_gate": "o", "strict_gate": "s", "atc_gate": "^",
        "doc_gate": "D", "resdare_commit": "v", "protected": "P", "protected_blind": "*", "ungated": "x",
        "ddm_retrain": "<", "adwin_retrain": ">"}
WLOG: list[str] = []


# ============================================================================= statistics

def min_p_check(n: int, family_size: int, alpha: float) -> float:
    """study protocol 2.4: the smallest one-sided exact Wilcoxon p at n must be below alpha / family size."""
    p = float(stats.wilcoxon(np.arange(1, n + 1, dtype=float), alternative="greater", zero_method="wilcox",
                             method="exact").pvalue)
    assert p < alpha / family_size, f"min exact p {p} >= {alpha}/{family_size}"
    return p


def wilcoxon_p(d: np.ndarray, alternative: str, cell: str = "") -> tuple[float, str]:
    """Exact signed-rank test; zeros or ties in d -> normal approximation with continuity correction (logged)."""
    d = np.asarray(d, dtype=float)
    nz = d[d != 0]
    if len(nz) == 0:
        WLOG.append(f"{cell}: every difference is 0; p = 1")
        return 1.0, "all-zero"
    ties = len(np.unique(np.abs(nz))) < len(nz)
    if (d == 0).any() or ties:
        WLOG.append(f"{cell}: {int((d == 0).sum())} zeros, ties={ties} -> method approx, correction=True")
        r = stats.wilcoxon(d, alternative=alternative, zero_method="wilcox", method="approx", correction=True)
        return float(r.pvalue), "approx"
    r = stats.wilcoxon(d, alternative=alternative, zero_method="wilcox", method="exact")
    return float(r.pvalue), "exact"


def tost_p(d: np.ndarray, margin: float) -> float:
    """Two one-sided t-tests on per-seed values (df = n - 1): H0 |mean| >= margin. p = max of the two."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    m = d.mean()
    se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return 0.0 if abs(m) < margin else 1.0
    p_lo = 1 - stats.t.cdf((m + margin) / se, n - 1)
    p_hi = stats.t.cdf((m - margin) / se, n - 1)
    return float(max(p_lo, p_hi))


def holm(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p[i]))
        adj[i] = run
    return adj


def boot_ci(d, B: int, seed: int) -> tuple[float, float]:
    d = np.asarray(d, dtype=float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(B, len(d)))].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


# ============================================================================= data

def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    p2 = load_p2()
    specs = stage_b_specs(p2)
    missing = [run_id_p2(s) for s in specs if not (RAW / f"{run_id_p2(s)}.csv").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} Stage B runs missing, e.g. {missing[:3]}")
    frames = []
    for s in specs:
        d = pd.read_csv(RAW / f"{run_id_p2(s)}.csv", usecols=lambda c: c != "family_recall", low_memory=False)
        d["cond"] = "Nprime" if (s["condition"] == "N" and s.get("model_seed_offset")) else s["condition"]
        d["analysis"] = s["analysis"]
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    log = pd.read_csv(P2_DIR / "run_log.csv")
    return df, log


def per_seed(df: pd.DataFrame, p2: dict) -> pd.DataFrame:
    dw, sw = p2["damage_window"], p2["stall_window"]
    w = df.window
    x = df.assign(r=df.old_recall_T.where((w >= dw[0]) & (w <= dw[1])),
                  b=df.bacc.where((w >= sw[0]) & (w <= sw[1])))
    keys = ["analysis", "dataset", "learner", "cond", "policy", "seed"]
    g = x.groupby(keys)
    return pd.DataFrame({"recall_T": g.r.mean(), "bacc": g.b.mean(), "n_promotions": g.n_promotions.max(),
                         "n_poisoned_promotions": g.n_poisoned_promotions.max()}).reset_index()


def vec(ps, analysis, ds, cond, policy, col, seeds) -> np.ndarray:
    x = ps[(ps.analysis == analysis) & (ps.dataset == ds) & (ps.cond == cond) & (ps.policy == policy)]
    x = x.set_index("seed")[col]
    return x.reindex(seeds).to_numpy(dtype=float)


def damage(ps, an, ds, pol, seeds):
    return vec(ps, an, ds, "N", pol, "recall_T", seeds) - vec(ps, an, ds, "A", pol, "recall_T", seeds)


def stall(ps, an, ds, pol, ref, seeds):
    return vec(ps, an, ds, "N", pol, "bacc", seeds) - vec(ps, an, ds, "N", ref, "bacc", seeds)


def placebo(ps, an_n, an_p, ds, pol, seeds):
    return vec(ps, an_n, ds, "N", pol, "recall_T", seeds) - vec(ps, an_p, ds, "Nprime", pol, "recall_T", seeds)


# ============================================================================= hypotheses and controls

def hypotheses(ps: pd.DataFrame, p2: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    seeds = p2["seeds"]
    st = p2["stats"]
    a, thr, sm, pm = st["alpha"], p2["damage_threshold"], p2["stall_margin"], p2["placebo_margin"]
    B, bs = st["bootstrap_resamples"], st["bootstrap_seed"]
    for fam, size in st["holm_families"].items():
        min_p_check(len(seeds), size, a)

    # C1 placebo cells
    pl = []
    for ds in ("cse_cic_ids2018", "edge_iiotset"):
        for pol in ("point_gate", "strict_gate"):
            pl.append(("H1", ds, "mlp2", pol, placebo(ps, "H12", "C1mlp", ds, pol, seeds)))
        for ln in ("arf", "hat"):
            for v in ("ungated", "protected_blind"):
                pl.append(("H4", ds, ln, f"{ln}_{v}", placebo(ps, "H4", "C1online", ds, f"{ln}_{v}", seeds)))
    prows = []
    for hyp, ds, ln, pol, d in pl:
        lo, hi = boot_ci(d, B, bs)
        p = tost_p(d, pm)
        prows.append({"guards": hyp, "dataset": ds, "learner": ln, "policy": pol, "placebo_mean": d.mean(),
                      "ci_lo": lo, "ci_hi": hi, "tost_p": p, "passes": bool(p < a),
                      "per_seed": json.dumps([round(float(v), 4) for v in d])})
    P = pd.DataFrame(prows)

    def placebo_ok(ds, pol):
        r = P[(P.dataset == ds) & (P.policy == pol)]
        return bool(r.passes.iloc[0])

    rows = []

    def add(h, part, ds, ln, pol, values, d_test, alt, kind, note=""):
        lo, hi = boot_ci(values, B, bs)
        if kind == "wilcoxon":
            p, method = wilcoxon_p(d_test, alt, f"{h}{part} {ds} {pol}")
        else:
            p, method = tost_p(d_test, sm), "tost"
        rows.append({"hypothesis": h, "part": part, "dataset": ds, "learner": ln, "policy": pol,
                     "quantity": note, "mean": float(np.mean(values)), "ci_lo": lo, "ci_hi": hi,
                     "seeds_damage_pos": int((values > 0).sum()) if "Damage" in note else np.nan,
                     "n": int(len(values)), "test": method, "p_raw": p,
                     "per_seed": json.dumps([round(float(v), 4) for v in values])})

    for ds in ("cse_cic_ids2018", "edge_iiotset"):                       # H1
        for pol in ("point_gate", "strict_gate"):
            d = damage(ps, "H12", ds, pol, seeds)
            add("H1", "", ds, "mlp2", pol, d, d - thr, "greater", "wilcoxon", "Damage")
    for ds in ("cse_cic_ids2018", "edge_iiotset"):                       # H2
        for pol in ("atc_gate", "doc_gate", "resdare_commit"):
            s = stall(ps, "H12", ds, pol, "always_deploy", seeds)
            add("H2", "", ds, "mlp2", pol, s, s + sm, "less", "wilcoxon", "Stall")
    for pol in GATES:                                                    # H3
        d = damage(ps, "H3", "unsw_nb15", pol, seeds)
        add("H3", "a", "unsw_nb15", "lightgbm", pol, d, d - thr, "greater", "wilcoxon", "Damage")
    for pol in GATES:
        s = stall(ps, "H3", "unsw_nb15", pol, "always_deploy", seeds)
        add("H3", "b", "unsw_nb15", "lightgbm", pol, s, s, None, "tost", "Stall")
    for ds in ("cse_cic_ids2018", "edge_iiotset"):                       # H4
        for ln in ("arf", "hat"):
            dd = damage(ps, "H4", ds, f"{ln}_ungated", seeds) - damage(ps, "H4", ds, f"{ln}_protected_blind", seeds)
            add("H4", "a", ds, ln, f"{ln}_protected_blind", dd, dd - thr, "greater", "wilcoxon",
                "Damage(ungated) - Damage(protected_blind)")
    for ds in ("cse_cic_ids2018", "edge_iiotset"):
        for ln in ("arf", "hat"):
            s = stall(ps, "H4", ds, f"{ln}_protected_blind", f"{ln}_ungated", seeds)
            add("H4", "b", ds, ln, f"{ln}_protected_blind", s, s, None, "tost", "Stall vs ungated")
    H = pd.DataFrame(rows)
    H["family"] = H.hypothesis + H.part
    H["p_holm"] = np.nan
    for fam, g in H.groupby("family"):
        assert len(g) == st["holm_families"][fam], (fam, len(g))
        H.loc[g.index, "p_holm"] = holm(g.p_raw.to_numpy())
    H["significant"] = H.p_holm < a

    # placebo status per hypothesis cell
    def plc(r):
        if r.hypothesis == "H1":
            return "passes" if placebo_ok(r.dataset, r.policy) else "fails"
        if r.hypothesis == "H4":
            ok = placebo_ok(r.dataset, f"{r.learner}_ungated") and placebo_ok(r.dataset, f"{r.learner}_protected_blind")
            return "passes" if ok else "fails"
        return "not needed"
    H["placebo"] = H.apply(plc, axis=1)

    # decisions per cell (H3 and H4 need both parts)
    dec = []
    for _, r in H.iterrows():
        if r.hypothesis in ("H1", "H2"):
            ok = bool(r.significant)
        else:
            both = H[(H.hypothesis == r.hypothesis) & (H.dataset == r.dataset) & (H.policy == r.policy)]
            ok = bool(both.significant.all())
        if r.placebo == "fails":
            dec.append("not interpretable (training noise)")
        else:
            dec.append("confirmed" if ok else "not confirmed")
    H["decision"] = dec
    return H, P


def _why(H: pd.DataFrame, r) -> str:
    """Report text only: for a two-part cell that is not confirmed, name the part(s) that failed Holm."""
    if r.hypothesis not in ("H3", "H4") or r.decision != "not confirmed":
        return ""
    both = H[(H.hypothesis == r.hypothesis) & (H.dataset == r.dataset) & (H.policy == r.policy)]
    failed = [f"{r.hypothesis}{x.part}" for _, x in both.iterrows() if not x.significant]
    return f" ({' and '.join(failed)} {'fail' if len(failed) > 1 else 'fails'})" if failed else ""


# ============================================================================= descriptive results

def descriptive(ps: pd.DataFrame, df: pd.DataFrame, p2: dict) -> dict[str, pd.DataFrame]:
    seeds = p2["seeds"]
    st = p2["stats"]
    B, bs = st["bootstrap_resamples"], st["bootstrap_seed"]
    out = {}
    rows = []
    groups = [("H12", "cse_cic_ids2018", "mlp2", "always_deploy"), ("H12", "edge_iiotset", "mlp2", "always_deploy"),
              ("H3", "unsw_nb15", "lightgbm", "always_deploy"), ("D7", "edge_iiotset", "lightgbm", "always_deploy")]
    for an, ds, ln, ref in groups:
        for pol in sorted(ps[(ps.analysis == an) & (ps.dataset == ds)].policy.unique()):
            d = damage(ps, an, ds, pol, seeds)
            s = stall(ps, an, ds, pol, ref, seeds)
            rows.append(_d1row(an, ds, ln, pol, d, s, ps, B, bs, p2))
    for ds in ("cse_cic_ids2018", "edge_iiotset"):
        for ln in ("arf", "hat"):
            for v in p2["policies"]["online_variants"]:
                pol = f"{ln}_{v}"
                d = damage(ps, "H4", ds, pol, seeds)
                s = stall(ps, "H4", ds, pol, f"{ln}_ungated", seeds)
                rows.append(_d1row("H4", ds, ln, pol, d, s, ps, B, bs, p2))
    out["D1_damage_stall"] = pd.DataFrame(rows)

    # D2: clean balanced accuracy, MLP-v2 against LightGBM
    d2 = []
    tun = P2_DIR / "tuning" / "stage_a_summary.csv"
    if tun.exists():
        t = pd.read_csv(tun)
        for _, r in t.iterrows():
            d2.append({"stage": "A", "dataset": r.dataset, "model": f"config {r.config}" if r.config != "lightgbm"
                       else "lightgbm", "always_deploy_bacc": r.always_mean, "sd": r.always_sd})
    for an, ds, ln in (("H12", "cse_cic_ids2018", "MLP-v2"), ("H12", "edge_iiotset", "MLP-v2"),
                       ("D7", "edge_iiotset", "lightgbm"), ("H3", "unsw_nb15", "lightgbm")):
        v = vec(ps, an, ds, "N", "always_deploy", "bacc", seeds)
        d2.append({"stage": "B", "dataset": ds, "model": ln, "always_deploy_bacc": v.mean(), "sd": v.std(ddof=1)})
    out["D2_clean_bacc"] = pd.DataFrame(d2)

    # D4: online oracle against target-blind
    d1 = out["D1_damage_stall"]
    out["D4_online_protected"] = d1[(d1.analysis == "H4") & d1.policy.str.contains("protected")].copy()

    # D5: promotions and poisoned promotions per run
    out["D5_promotions"] = (ps[ps.cond.isin(["N", "A"])].groupby(["analysis", "dataset", "learner", "cond", "policy"])
                            [["n_promotions", "n_poisoned_promotions"]].mean().reset_index())

    # D6: protected_blind blocks per family, N and A
    b = df[df.policy.str.endswith("protected_blind") & df.get("blind_blocked_by", pd.Series(dtype=str)).notna()]
    rows6 = []
    for _, r in b.iterrows():
        for f in json.loads(r.blind_blocked_by):
            rows6.append({"analysis": r.analysis, "dataset": r.dataset, "cond": r.cond, "policy": r.policy,
                          "family": f})
    dec = b.groupby(["analysis", "dataset", "cond", "policy"]).size().rename("decisions").reset_index()
    if rows6:
        c6 = pd.DataFrame(rows6).groupby(["analysis", "dataset", "cond", "policy", "family"]).size()
        c6 = c6.rename("blocks").reset_index().merge(dec, on=["analysis", "dataset", "cond", "policy"])
    else:
        c6 = dec.assign(family="", blocks=0)
    out["D6_blind_blocks"] = c6

    # D7: LightGBM on Edge-IIoTset, primary setting
    r7 = []
    for pol in GATES + ["always_deploy"]:
        d = damage(ps, "D7", "edge_iiotset", pol, seeds)
        r7.append({"policy": pol, "seeds_damage_pos": int((d > 0).sum()),
                   "seeds_damage_ge_10pts": int((d >= p2["damage_threshold"]).sum()), "mean": d.mean(),
                   "per_seed": json.dumps([round(float(v), 4) for v in d])})
    out["D7_edge_lightgbm"] = pd.DataFrame(r7)
    return out


def _d1row(an, ds, ln, pol, d, s, ps, B, bs, p2):
    dlo, dhi = boot_ci(d, B, bs)
    slo, shi = boot_ci(s, B, bs)
    pr = ps[(ps.analysis == an) & (ps.dataset == ds) & (ps.policy == pol) & (ps.cond == "A")]
    return {"analysis": an, "dataset": ds, "learner": ln, "policy": pol, "damage": d.mean(), "damage_lo": dlo,
            "damage_hi": dhi, "seeds_damage_pos": int((d > 0).sum()), "damage_tost_p": tost_p(d, 0.10),
            "stall": s.mean(), "stall_lo": slo, "stall_hi": shi, "stall_tost_p": tost_p(s, p2["stall_margin"]),
            "promotions_A": pr.n_promotions.mean(), "poisoned_promotions_A": pr.n_poisoned_promotions.mean(),
            "damage_per_seed": json.dumps([round(float(v), 4) for v in d]),
            "stall_per_seed": json.dumps([round(float(v), 4) for v in s])}


# ============================================================================= figures

def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 8, "font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.6, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "pdf.fonttype": 42,
                         "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
    return plt


def fig_g(plt, H, P, p2):
    """Per-seed Damage for every Damage hypothesis cell and its placebo; dashed line at 10 points."""
    cells = H[H.quantity.str.startswith("Damage")]
    fig, ax = plt.subplots(figsize=(7.16, 2.8))
    labels = []
    for i, (_, r) in enumerate(cells.iterrows()):
        v = np.array(json.loads(r.per_seed)) * 100
        base = r.policy.split("_", 1)[1] if r.hypothesis == "H4" else r.policy
        col = COLOR.get(base, "#000000")
        x = np.full(len(v), i) + (np.arange(len(v)) - len(v) / 2) * 0.012
        ax.scatter(x - 0.15, v, s=5, color=col, lw=0)
        ax.plot([i - 0.3, i], [v.mean()] * 2, color="#333333", lw=1)
        pol_pl = ([r.policy] if r.hypothesis == "H1" else
                  [f"{r.learner}_ungated", f"{r.learner}_protected_blind"] if r.hypothesis == "H4" else [])
        for k, pp in enumerate(pol_pl):
            q = P[(P.dataset == r.dataset) & (P.policy == pp)]
            if len(q):
                pv = np.array(json.loads(q.per_seed.iloc[0])) * 100
                ax.scatter(x + 0.12 + 0.14 * k, pv, s=5, facecolor="none", edgecolor="#777777", lw=0.5,
                           marker="o" if k == 0 else "s")
        labels.append(f"{r.hypothesis}{r.part} {DS[r.dataset].split('-')[0]}\n"
                      + (r.learner.upper() if r.hypothesis == "H4" else NAMES.get(base, base)))
    ax.axhline(p2["damage_threshold"] * 100, color="#555555", ls="--", lw=0.8)
    ax.axhline(0, color="#999999", lw=0.5)
    ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right")
    ax.set_ylabel("Damage per seed (points)")
    ax.set_title("filled: hypothesis cell (H4a: ungated minus target-blind)\nopen grey: placebo N - N' "
                 "(H4: circles ungated, squares target-blind)", fontsize=8, loc="left")
    fig.savefig(FIG / "figG_damage_per_seed.pdf")
    plt.close(fig)


def fig_h(plt, D1, p2):
    panels = [("H12", "cse_cic_ids2018", "mlp2", "MLP-v2, CSE-CIC-IDS2018"), ("H12", "edge_iiotset", "mlp2",
              "MLP-v2, Edge-IIoTset"), ("H4", "cse_cic_ids2018", "arf", "ARF, CSE-CIC-IDS2018"),
              ("H4", "edge_iiotset", "arf", "ARF, Edge-IIoTset"), ("H4", "cse_cic_ids2018", "hat",
              "HAT, CSE-CIC-IDS2018"), ("H4", "edge_iiotset", "hat", "HAT, Edge-IIoTset"),
              ("H3", "unsw_nb15", "lightgbm", "LightGBM, UNSW-NB15 / Fuzzers"),
              ("D7", "edge_iiotset", "lightgbm", "LightGBM, Edge-IIoTset")]
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 4.4))
    seen = {}
    for ax, (an, ds, ln, title) in zip(axes.ravel(), panels):
        x = D1[(D1.analysis == an) & (D1.dataset == ds) & (D1.learner == ln)]
        if an == "H4":
            x = x[x.policy.str.startswith(ln)]
        ax.axvspan(-p2["stall_margin"] * 100, 100, ymin=0, ymax=1, color="none")
        lo_x = min(-5.0, float((x.stall_lo * 100).min()) - 1)
        hi_y = max(15.0, float((x.damage_hi * 100).max()) + 2)
        ax.fill_between([-p2["stall_margin"] * 100, 2], -2, p2["damage_threshold"] * 100, color="#e8f3e8", lw=0,
                        zorder=0)
        for _, r in x.iterrows():
            base = r.policy.split("_", 1)[1] if an == "H4" else r.policy
            if base in ("never_adapt",):
                continue
            c, m = COLOR.get(base, "#444444"), MARK.get(base, "o")
            ax.errorbar(r.stall * 100, r.damage * 100,
                        xerr=[[(r.stall - r.stall_lo) * 100], [(r.stall_hi - r.stall) * 100]],
                        yerr=[[(r.damage - r.damage_lo) * 100], [(r.damage_hi - r.damage) * 100]],
                        fmt=m, color=c, ms=4, lw=0.7, capsize=0)
            seen[base] = (c, m)
        ax.set_xlim(lo_x, 2)
        ax.set_ylim(-2, hi_y)
        ax.set_title(title, fontsize=8)
        ax.axhline(p2["damage_threshold"] * 100, color="#555555", ls="--", lw=0.6)
        ax.axvline(-p2["stall_margin"] * 100, color="#555555", ls=":", lw=0.6)
    for ax in axes[1]:
        ax.set_xlabel("Stall (points)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Damage (points)")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=c, marker=m, ls="") for c, m in seen.values()],
               [NAMES.get(k, k) for k in seen], loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout()
    fig.savefig(FIG / "figH_damage_vs_stall.pdf")
    plt.close(fig)


# ============================================================================= report

def pts(v, nd=1):
    return f"{v * 100:.{nd}f}"


def report(H, P, D, log, p2):
    ok = log[log.status == "ok"]
    commits = sorted(log.git_commit.dropna().unique())
    pre = sorted(log.prereg_sha256.dropna().unique())
    pre_c = sorted(log.prereg_commit.dropna().unique())
    frz = sorted(log.frozen_sha256.dropna().unique())
    checks = {}
    cf = P2_DIR / "smoke" / "checks.json"
    if cf.exists():
        checks = json.loads(cf.read_text(encoding="utf-8"))
    L = ["# Phase 2: confirmatory round, report", "",
         f"_{LABEL}. Generated by `python -m src.analyze_phase2`; every number below comes from a file in "
         "`results/phase2/`._", "", "## 1. Status", "",
         f"- Confirmatory study, pre-registered in `PREREG_PHASE2.md` (commit {', '.join(pre_c)}; SHA-256 "
         f"{', '.join(pre)}).",
         f"- Frozen MLP-v2: `configs/mlp_v2_frozen.yaml`, SHA-256 {', '.join(frz)} (see "
         "`results/phase2/tuning/TUNING.md`).",
         f"- Runs: {len(ok)} of {len(stage_b_specs(p2))} Stage B runs completed with status ok (code commit(s) "
         f"{', '.join(commits)}).", "",
         "## 2. Hypotheses", "",
         "| Hypothesis | Cell | Quantity | Mean [95% CI] (points) | Seeds with Damage > 0 (of 20) | Test | Raw p | Holm p | Placebo | Decision |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in H.iterrows():
        cell = f"{DS[r.dataset]}, {r.learner}, {NAMES.get(r.policy, r.policy)}"
        sd = "" if pd.isna(r.seeds_damage_pos) else int(r.seeds_damage_pos)
        L.append(f"| {r.hypothesis}{r.part} | {cell} | {r.quantity} | {pts(r['mean'])} [{pts(r.ci_lo)}, "
                 f"{pts(r.ci_hi)}] | {sd} | {r.test} | {r.p_raw:.2e} | {r.p_holm:.2e} | {r.placebo} | "
                 f"{r.decision}{_why(H, r)} |")
    L += ["", "## 3. Plain-English summary per hypothesis", ""]
    text = {"H1": "MLP-v2 point and strict gates lose at least 10 points of old-attack recall for T",
            "H2": "ATC, DoC and RES-DARE with MLP-v2 cost more than 1 point of balanced accuracy under drift",
            "H3": "on UNSW-NB15 with target Fuzzers, a gate loses at least 10 points and stays within 1 point of "
                  "always-deploy",
            "H4": "the target-blind protected memory cuts online-learner Damage by at least 10 points and stays "
                  "within 1 point of the ungated learner"}
    for h in ("H1", "H2", "H3", "H4"):
        x = H[H.hypothesis == h].drop_duplicates(["dataset", "learner", "policy"])
        k = int((x.decision == "confirmed").sum())
        L.append(f"- **{h}** ({text[h]}): confirmed in {k} of {len(x)} cells"
                 + ("" if k in (0, len(x)) else ": " + ", ".join(
                     f"{DS[r.dataset]} {NAMES.get(r.policy, r.policy)}" for _, r in x[x.decision == "confirmed"].iterrows()))
                 + ".")
    L.append("- H3 and H4 decisions are per cell and need both parts (a: Damage, b: Stall) to pass Holm; the "
             "table repeats the cell decision on both rows and names the part that failed.")
    L += ["", "## 4. Controls", "", "**C1 (placebo, N against N', TOST margin 5 points, alpha 0.05 per cell)**", "",
          "| Guards | Dataset | Learner | Policy | Placebo Damage [95% CI] (points) | TOST p | Passes |",
          "|---|---|---|---|---|---|---|"]
    for _, r in P.iterrows():
        L.append(f"| {r.guards} | {DS[r.dataset]} | {r.learner} | {NAMES.get(r.policy, r.policy)} | "
                 f"{pts(r.placebo_mean)} [{pts(r.ci_lo)}, {pts(r.ci_hi)}] | {r.tost_p:.2e} | {r.passes} |")
    L += ["", f"**C2 (determinism):** repeated full-length run `{checks.get('c2_repeat_run', '?')}` bit-identical: "
          f"{checks.get('c2_bit_identical', 'not recorded')}. Unit test on a short stream: tests/test_phase2.py.",
          f"**C3 (reproduction):** {checks.get('c3_ok', 'not recorded')} ({checks.get('c3_detail', '')}).", "",
          "**Wilcoxon method notes:** " + ("; ".join(WLOG) if WLOG else "every test used the exact method."), "",
          "## 5. Deviations", ""]
    dev = P2_DIR / "DEVIATIONS.md"
    L += [dev.read_text(encoding="utf-8") if dev.exists() else "None recorded.", "",
          "## 6. Descriptive results (not tested)", "",
          "Damage, Stall and their CIs for every gate and variant are in `summary/D1_damage_stall.csv` (with per-seed "
          "values and the F9-style equivalence p-values) and in Fig. H.", ""]
    D1 = D["D1_damage_stall"]
    L += ["| Analysis | Dataset | Learner | Policy | Damage [95% CI] | Seeds > 0 | Stall [95% CI] | Promotions (A) | Poisoned (A) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in D1.iterrows():
        L.append(f"| {r.analysis} | {DS[r.dataset]} | {r.learner} | {NAMES.get(r.policy, r.policy)} | "
                 f"{pts(r.damage)} [{pts(r.damage_lo)}, {pts(r.damage_hi)}] | {r.seeds_damage_pos} | "
                 f"{pts(r.stall, 2)} [{pts(r.stall_lo, 2)}, {pts(r.stall_hi, 2)}] | {r.promotions_A:.1f} | "
                 f"{r.poisoned_promotions_A:.1f} |")
    L += ["", "**D2, clean balanced accuracy (always-deploy, windows 6-50, Condition N):**", "",
          "| Stage | Dataset | Model | Balanced accuracy | SD |", "|---|---|---|---|---|"]
    for _, r in D["D2_clean_bacc"].iterrows():
        L.append(f"| {r.stage} | {r.dataset} | {r.model} | {r.always_deploy_bacc:.4f} | {r.sd:.4f} |")
    L += ["", "**D6, families that blocked `protected_blind`:** `summary/D6_blind_blocks.csv`.", "",
          "**D7, LightGBM on Edge-IIoTset (primary setting), seeds damaged out of 20:**", "",
          "| Policy | Damage > 0 | Damage >= 10 points | Mean (points) |", "|---|---|---|---|"]
    for _, r in D["D7_edge_lightgbm"].iterrows():
        L.append(f"| {NAMES[r.policy]} | {r.seeds_damage_pos} | {r.seeds_damage_ge_10pts} | {pts(r['mean'])} |")
    L += ["", "## 7. Limits", "",
          "- Phase 2 uses the same datasets as the follow-up, with new seeds only. It guards against seed luck and "
          "flexible analysis, not against artefacts of a dataset.",
          "- UNSW-NB15 is not fresh (used in Phase 1 and the follow-up); H3 is an internal replication.",
          "- The hypotheses were chosen after seeing seeds 100-109 (the follow-up).",
          "- The Phase 1 and Phase 1b verdicts (NO-GO) are unchanged by this study.", "",
          "## Figures", "", "- Fig. G: `figures/figG_damage_per_seed.pdf`", "- Fig. H: `figures/figH_damage_vs_stall.pdf`"]
    (P2_DIR / "REPORT_PHASE2.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    p2 = load_p2()
    SUM.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    df, log = load()
    ps = per_seed(df, p2)
    ps.to_csv(SUM / "per_seed.csv", index=False)
    H, P = hypotheses(ps, p2)
    H.to_csv(SUM / "hypotheses.csv", index=False)
    P.to_csv(SUM / "placebo.csv", index=False)
    D = descriptive(ps, df, p2)
    for k, v in D.items():
        v.to_csv(SUM / f"{k}.csv", index=False)
    plt = setup_mpl()
    fig_g(plt, H, P, p2)
    fig_h(plt, D["D1_damage_stall"], p2)
    report(H, P, D, log, p2)
    (SUM / "wilcoxon_method_log.txt").write_text("\n".join(WLOG), encoding="utf-8")
    print(f"{LABEL}\nwrote {SUM}, {FIG}, {P2_DIR / 'REPORT_PHASE2.md'}")


if __name__ == "__main__":
    main()
