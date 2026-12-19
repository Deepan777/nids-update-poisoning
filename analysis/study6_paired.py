"""Study 6: paired differences, Hodges-Lehmann estimates and recall, from the raw run files only."""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results/phase5/raw"
d = pd.concat([pd.read_csv(f) for f in sorted(RAW.glob("P5-*.csv"))], ignore_index=True)
d["cell"] = d.target.map({"Fuzzers": "c2", "Exploits": "c3"})
print(list(d.columns))
w = d[d.window.between(26, 45)]
rec = 100 * w.groupby(["cell", "arm", "policy", "seed"]).old_recall_T.mean()
def dmg(c, a, p): return (rec[c, "N", p] - rec[c, a, p])
def hl(x):
    x = np.asarray(x); i, j = np.triu_indices(len(x)); return np.median((x[i] + x[j]) / 2)
def boot(x):
    x = np.asarray(x); r = np.random.default_rng(20261218); m = x[r.integers(0, len(x), (10000, len(x)))].mean(1)
    return np.round(np.percentile(m, [2.5, 97.5]), 2)
for c in ("c2", "c3"):
    print("==", c)
    for a in ("A-send", "A-both"):
        for p in ("always_deploy", "point_gate", "protected_blind", "ddm_retrain"):
            x = dmg(c, a, p); print(a, p, "mean %.3f HL %.3f max %.2f ge10 %d" % (x.mean(), hl(x), x.max(), (x >= 10 - 1e-9).sum()), boot(x))
        y = dmg(c, a, "point_gate") - dmg(c, a, "protected_blind"); print(a, "point-safeguard %.3f" % y.mean(), boot(y), "lower on", (y > 0).sum())
        y = dmg(c, a, "ddm_retrain") - dmg(c, a, "protected_blind"); print(a, "ddm-safeguard %.3f" % y.mean(), boot(y), "lower on", (y > 0).sum())
    y = dmg(c, "A-both", "always_deploy") - dmg(c, "A-send0", "always_deploy"); print("both-send0 always %.3f" % y.mean(), boot(y))
    print(rec[c].unstack("seed").mean(axis=1).unstack("arm").round(2).loc[["never_adapt", "always_deploy", "point_gate", "protected_blind"]])
