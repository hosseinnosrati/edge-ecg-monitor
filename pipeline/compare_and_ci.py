"""Before/after comparison on DS2 (22-feature vs 34-feature configuration on the current C pipeline) and record-level
bootstrap CIs for the external test sets. Hyperparameters fixed (sqrt weights, depth 4, 50 trees)."""
import os, sys, glob, json, numpy as np, joblib
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from evaluate_fixed_lib import stack, metrics, CL
from common import DS1, DS2
from cv_design_v3 import FSETS
from sklearn.ensemble import RandomForestClassifier
B = 1000
def fit(X, y, cols):
    cls, cnt = np.unique(y, return_counts=True); w = {c: float(np.sqrt(len(y) / (len(cls) * n))) for c, n in zip(cls, cnt)}
    return RandomForestClassifier(50, max_depth=4, class_weight=w, random_state=42, n_jobs=-1).fit(X[:, cols], y)
def boot(rng, yt, yp, g, stat):
    recs = np.unique(g); idx = {r: np.where(g == r)[0] for r in recs}; out = []
    for _ in range(B):
        s = np.concatenate([idx[r] for r in rng.choice(recs, len(recs))]); out.append(stat(yt[s], yp[s]))
    return np.array(out)
def se_ppv(yt, yp):
    o = []
    for c in CL:
        tp = np.sum((yt == c) & (yp == c)); o += [tp / max(1, np.sum(yt == c)), tp / max(1, np.sum(yp == c))]
    return o
def cis(bs): return {c: dict(Se=[float(v) for v in np.percentile(bs[:, 2 * i], [2.5, 97.5])], PPV=[float(v) for v in np.percentile(bs[:, 2 * i + 1], [2.5, 97.5])]) for i, c in enumerate(CL)}
if __name__ == "__main__":
    rng = np.random.default_rng(0); R = {}
    X1, y1, g1 = stack(DS1, "ann"); X2, y2, g2 = stack(DS2, "ann"); m1, m2 = np.isin(y1, CL), np.isin(y2, CL)
    X1, y1, X2, y2, g2 = X1[m1], y1[m1], X2[m2], y2[m2], g2[m2]; P = {}
    for name, fs in (("before_22", "A22"), ("after_34", "C34_all")):
        mdl = fit(X1, y1, FSETS[fs]); P[name] = mdl.predict(X2[:, FSETS[fs]]); mm = metrics(y2, P[name])
        R[name] = dict(metrics=mm, CI95=cis(boot(rng, y2, P[name], g2, se_ppv)), macroF1=float(np.mean([mm[c]["F1"] for c in CL])))
        print(name, round(R[name]["macroF1"], 4), {c: (round(100 * mm[c]["Se"], 1), round(100 * mm[c]["PPV"], 1), round(100 * mm[c]["F1"], 1)) for c in CL})
    def f1s(yt, ya, yb):
        def f(yp, c="S"): tp = np.sum((yt == c) & (yp == c)); return 2 * tp / max(1, np.sum(yt == c) + np.sum(yp == c))
        return f(yb) - f(ya)
    recs = np.unique(g2); idx = {r: np.where(g2 == r)[0] for r in recs}; d = []
    for _ in range(B):
        s = np.concatenate([idx[r] for r in rng.choice(recs, len(recs))]); d.append(f1s(y2[s], P["before_22"][s], P["after_34"][s]))
    R["S_F1_diff_after_minus_before"] = dict(point=float(f1s(y2, P["before_22"], P["after_34"])), CI95=[float(v) for v in np.percentile(d, [2.5, 97.5])])
    print("S F1 diff", R["S_F1_diff_after_minus_before"])
    R["DS2_S_by_record"] = {r: dict(n=int(np.sum((g2 == r) & (y2 == "S"))), tp_before=int(np.sum((g2 == r) & (y2 == "S") & (P["before_22"] == "S"))),
        tp_after=int(np.sum((g2 == r) & (y2 == "S") & (P["after_34"] == "S"))), fp_before=int(np.sum((g2 == r) & (y2 != "S") & (P["before_22"] == "S"))),
        fp_after=int(np.sum((g2 == r) & (y2 != "S") & (P["after_34"] == "S")))) for r in recs}
    for r, v in R["DS2_S_by_record"].items():
        if v["n"] > 20 or v["fp_after"] > 50: print(r, v)
    Xa, ya = np.vstack([X1, X2]), np.concatenate([y1, y2]); mods = {fs: fit(Xa, ya, FSETS[fs]) for fs in ("A22", "C34_all")}
    for db in ("INCART", "SVDB"):
        Xs, ys, gs = [], [], []
        for f in sorted(glob.glob(f"{ROOT}/cache_ext/{db}_*_ann.joblib")):
            rr, F, lab, ann, labs = joblib.load(f); Xs.append(F); ys.append(lab); gs += [os.path.basename(f).split("_")[1]] * len(lab)
        Xs, ys, gs = np.vstack(Xs), np.concatenate(ys), np.array(gs); m = np.isin(ys, CL); Xs, ys, gs = Xs[m], ys[m], gs[m]
        for fs, mdl in mods.items():
            yp = mdl.predict(Xs[:, FSETS[fs]]); mm = metrics(ys, yp); R[f"{db}_ann_DS1+DS2_{fs}"] = dict(metrics=mm, CI95=cis(boot(rng, ys, yp, gs, se_ppv)))
            print(db, fs, {c: (round(100 * mm[c]["Se"], 1), round(100 * mm[c]["PPV"], 1)) for c in CL})
    json.dump(R, open(f"{ROOT}/results/fixed/compare_and_ci.json", "w"), indent=1)
