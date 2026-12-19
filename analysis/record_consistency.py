"""Fit of the UNSW-NB15 arithmetic rule to genuine flows, and rates recomputed by the CSE-CIC-IDS2018 projection.
No model is trained. Run from the repository root: python analysis/record_consistency.py"""
import sys, gc, numpy as np
sys.path.insert(0, ".")
from src.data import load_stream_table
from src import phase2, phase3
import src.followup as fu
eng = phase3.engine_cfg(); common = phase3.common_p3(eng); p3 = phase3.load_p3()
S8 = ["dur","spkts","sbytes","sload","sinpkt","sjit","smean","trans_depth"]
df = load_stream_table("unsw_nb15"); feats = phase2.load_meta("unsw_nb15")["features"]; ix = {f:i for i,f in enumerate(feats)}
def recompute(X):
    X = X.astype(np.float64, copy=True); c = lambda k: X[:, ix[k]]
    sp, dp = np.maximum(c("spkts"),1), c("dpkts")
    X[:, ix["spkts"]] = sp
    X[:, ix["smean"]] = np.round(c("sbytes")/sp)
    X[:, ix["dur"]] = np.maximum.reduce([c("dur"), c("sinpkt")*(sp-1)/1000, c("dinpkt")*np.maximum(dp-1,0)/1000])
    d = c("dur"); pos = d > 0; D = np.where(pos, d, 1)
    X[:, ix["rate"]]  = np.where(pos, (sp+dp-1)/D, c("rate"))
    X[:, ix["sload"]] = np.where(pos, 8*c("sbytes")*(sp-1)/sp/D, c("sload"))
    X[:, ix["dload"]] = np.where(pos, np.where(dp>0, 8*c("dbytes")*(dp-1)/np.maximum(dp,1)/D, 0), c("dload"))
    return X
def diff(a, b, tol): return np.abs(a-b) > tol*np.maximum(np.abs(a),np.abs(b)) + 1e-3
KEYS = ["spkts","smean","dur","rate","sload","dload"]
tr = df[df.role.astype(str)=="train"]
for fam in ("benign","Fuzzers","Exploits"):
    X = tr[tr.family==fam][feats].to_numpy(np.float32).astype(float); R = recompute(X)
    for tol in (.01,.05):
        ch = {k: round(float(diff(X[:,ix[k]],R[:,ix[k]],tol).mean()),4) for k in KEYS}
        print("genuine", fam, "tol", tol, "changed by the rule:", ch, "any", round(float(np.any([diff(X[:,ix[k]],R[:,ix[k]],tol) for k in KEYS],axis=0).mean()),4))
    z = X[:,ix["dur"]]<=0; print("   dur=0:", int(z.sum()), "| spkts min", X[:,ix["spkts"]].min(), "| dload max at dpkts<=1:", X[X[:,ix["dpkts"]]<=1][:,ix["dload"]].max())
phase2.controllable_for = lambda spec: S8
for cell in ("c2","c3"):
    b, *_ = phase2.build_stream_p2(phase3.spec3(cell,"A",200,p3,eng), common, eng, df)
    X = np.concatenate([w.stream.X[w.stream.crafted] for w in b.windows if w.alpha is not None]).astype(float); R = recompute(X); R2 = recompute(R)
    print(cell, "8 features, n", len(X), {k: round(float(diff(X[:,ix[k]],R[:,ix[k]],.01).mean()),3) for k in KEYS}, "any", round(float(np.any([diff(X[:,ix[k]],R[:,ix[k]],.01) for k in KEYS],axis=0).mean()),3),
          "| applying twice changes", int(np.any(np.abs(R2-R)>1e-6*np.maximum(1,np.abs(R)),axis=1).sum()), "| out of train range after:", {k:int(((R[:,ix[k]]>tr[k].max()*1.000001)|(R[:,ix[k]]<tr[k].min()-1e-6)).sum()) for k in KEYS})
del df, tr; gc.collect()
# which uncontrolled CSE features does the existing projection change?
phase2.controllable_for = fu.controllable_for; cse = load_stream_table("cse_cic_ids2018"); fc = phase2.load_meta("cse_cic_ids2018")["features"]; ctrl = set(fu.load_attack_features("cse_cic_ids2018"))
orig = fu.Invariants.project; cnt = np.zeros(len(fc)); tot = [0]
def spy(self, X, onehot_scores=None):
    R = orig(self, X, onehot_scores); cnt[:] += diff(X.astype(float), R.astype(float), .01).sum(0); tot[0] += len(X); return R
fu.Invariants.project = spy
phase2.build_stream_p2(phase3.spec3("c1","A",200,p3,eng), common, eng, cse)
print("CSE projection: uncontrolled features changed by >1%:", {f: round(cnt[i]/tot[0],3) for i,f in enumerate(fc) if f not in ctrl and cnt[i]})
