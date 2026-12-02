"""Final evaluation of the revised (causal, C-implemented) pipeline.
Protocol: de Chazal DS1 (train) / DS2 (test), AAMI N/S/V/F, Q excluded; paced records excluded.
Model selection uses leave-records-out cross-validation on DS1 only. DS2 is touched once per reported configuration."""
import os, sys, json, itertools, subprocess, numpy as np, joblib
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from run_c import run, FEAT, DELAY
from common import DS1, DS2, match
from export_forest import export
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.metrics import confusion_matrix, f1_score
OUT = os.path.join(ROOT, "results", "fixed"); os.makedirs(OUT, exist_ok=True)
CL = ["N", "S", "V", "F"]; TOL = 54  # 150 ms
CACHE = os.path.join(ROOT, "cache_c")

def get(rec, mode):
    f = f"{CACHE}/{rec}_{mode}.joblib"
    if not os.path.exists(f): joblib.dump(run(rec, mode), f)
    return joblib.load(f)

def stack(recs, mode):
    X, y, g = [], [], []
    for r in recs:
        _, F, _, _, lab, _ = get(r, mode); X.append(F); y.append(lab); g += [r] * len(lab)
    return np.vstack(X), np.concatenate(y), np.array(g)

def metrics(yt, yp, classes=CL):
    cm = confusion_matrix(yt, yp, labels=classes); o = {"cm": cm.tolist(), "n": int(cm.sum()), "acc": float(np.trace(cm) / cm.sum())}
    for i, c in enumerate(classes):
        tp = cm[i, i]; fn = cm[i].sum() - tp; fp = cm[:, i].sum() - tp; tn = cm.sum() - tp - fn - fp
        o[c] = dict(Se=float(tp / max(1, tp + fn)), PPV=float(tp / max(1, tp + fp)), Sp=float(tn / max(1, tn + fp)),
                    F1=float(2 * tp / max(1, 2 * tp + fp + fn)), support=int(cm[i].sum()))
    return o

def rf(depth, ntree, cw="sqrt_balanced", seed=42):
    return RFW(depth, ntree, seed)

class RFW:
    """RandomForest with sqrt-inverse-frequency class weights computed on the training labels."""
    def __init__(self, depth, ntree, seed): self.depth, self.ntree, self.seed = depth, ntree, seed
    def fit(self, X, y):
        cls, cnt = np.unique(y, return_counts=True)
        w = {c: float(np.sqrt(len(y) / (len(cls) * n))) for c, n in zip(cls, cnt)}
        self.m = RandomForestClassifier(n_estimators=self.ntree, max_depth=self.depth, class_weight=w,
                                        random_state=self.seed, n_jobs=-1).fit(X[:, :NF], y)
        self.classes_ = self.m.classes_; self.estimators_ = self.m.estimators_; self.n_classes_ = self.m.n_classes_
        self.feature_importances_ = self.m.feature_importances_
        return self
    def predict(self, X): return self.m.predict(X[:, :NF])

R = {"delay_samples": DELAY}
# ---------------- 1. QRS detection (EC57 matching, 150 ms) -----------------
offs = []
for r in DS1:
    det, *_ , ann, lab, _ = get(r, "det")
    det = det; m = match(det, ann, TOL); offs += list(det[m[m >= 0]] - ann[m >= 0])
OFF = int(np.median(offs)); R["det_offset_samples_DS1_median"] = OFF
det_rows = {}
for r in DS1 + DS2:
    det, F, _, ann, _, _ = get(r, "det"); m = match(det - OFF, ann, TOL)
    tp = int((m >= 0).sum()); det_rows[r] = dict(n_ref=len(ann), tp=tp, fn=len(ann) - tp, fp=len(det) - tp)
for name, recs in [("DS1", DS1), ("DS2", DS2), ("all44", DS1 + DS2)]:
    s = {k: sum(det_rows[r][k] for r in recs) for k in ("n_ref", "tp", "fn", "fp")}
    s["Se"] = s["tp"] / s["n_ref"]; s["PPV"] = s["tp"] / (s["tp"] + s["fp"]); R[f"detection_{name}"] = s
R["detection_per_record"] = det_rows
print("detection", R["detection_DS1"], R["detection_DS2"], flush=True)

# ---------------- 2. design selected by DS1 leave-records-out CV (cv_design_ds1.py) -----------------
R["ds1_cv_design"] = json.load(open(f"{OUT}/cv_design_v3.json"))
SEL = "C34_all|sqrt|d4"; R["selected"] = SEL + "|t50"
NF, DEPTH, NTREE = 34, 4, 50
X1, y1, g1 = stack(DS1, "ann"); m1 = np.isin(y1, CL); X1, y1, g1 = X1[m1], y1[m1], g1[m1]
# ---------------- 3. final model on DS1 -> DS2 -----------------
final = rf(DEPTH, NTREE).fit(X1, y1)
joblib.dump(final.m, f"{OUT}/final_model_v3.joblib")
R["feature_importance"] = dict(zip(FEAT[:NF], map(float, final.feature_importances_)))
for mode in ["ann", "zp_ann"]:
    Xa, ya, ga = stack(DS1, mode); ma = np.isin(ya, CL)
    mdl = final if mode == "ann" else rf(DEPTH, NTREE).fit(Xa[ma], ya[ma])
    X2, y2, g2 = stack(DS2, mode); m2 = np.isin(y2, CL)
    p2 = mdl.predict(X2[m2]); R[f"DS2_{mode}"] = metrics(y2[m2], p2); R[f"DS2_{mode}"]["Q_excluded"] = int((y2 == "Q").sum())
    # VEB / SVEB detection in the EC57 sense (class vs all others)
    for c in ["V", "S"]:
        R[f"DS2_{mode}"][f"{c}_vs_rest"] = metrics(np.where(y2[m2] == c, c, "o"), np.where(p2 == c, c, "o"), [c, "o"])[c]
    # per-record bootstrap 95 % CI (resampling DS2 records)
    rng = np.random.default_rng(0); gs = g2[m2]; yt = y2[m2]; boot = {c: {"Se": [], "PPV": []} for c in CL}
    for _ in range(1000):
        pick = rng.choice(DS2, len(DS2), replace=True); idx = np.concatenate([np.where(gs == r)[0] for r in pick])
        mm = metrics(yt[idx], p2[idx])
        for c in CL: boot[c]["Se"].append(mm[c]["Se"]); boot[c]["PPV"].append(mm[c]["PPV"])
    R[f"DS2_{mode}"]["CI95"] = {c: {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in d.items()} for c, d in boot.items()}
    # binary N-vs-V model (comparable with the original manuscript's task)
    mb1 = np.isin(ya, ["N", "V"]); mb2 = np.isin(y2, ["N", "V"])
    pb = rf(DEPTH, NTREE).fit(Xa[mb1], ya[mb1]).predict(X2[mb2])
    R[f"DS2_{mode}"]["binary_NV"] = metrics(y2[mb2], pb, ["N", "V"])
    print(mode, "acc %.3f" % R[f"DS2_{mode}"]["acc"], {c: (round(R[f"DS2_{mode}"][c]["Se"], 3), round(R[f"DS2_{mode}"][c]["PPV"], 3)) for c in CL},
          "binNV V Se %.3f Sp %.3f PPV %.3f" % tuple(R[f"DS2_{mode}"]["binary_NV"]["V"][k] for k in ("Se", "Sp", "PPV")), flush=True)

# ---------------- 4. end-to-end with the causal detector -----------------
rows_t, rows_p = [], []; nfalse = 0; false_pred = {c: 0 for c in CL}
for r in DS2:
    det, F, _, ann, lab_ann, _ = get(r, "det"); m = match(det - OFF, ann, TOL)
    p = final.predict(F); dl = np.array(["?"] * len(det), object)
    # features are emitted for a subset of detections (first beat has no pre-RR) -> map by index
    _, Fall, _, _, _, _ = get(r, "det")
    dl[m[m >= 0]] = lab_ann[m >= 0]
    keep = np.isin(lab_ann, CL)
    for i in np.where(keep)[0]:
        rows_t.append(lab_ann[i]); rows_p.append(p[m[i]] if m[i] >= 0 else "missed")
    for j in np.where(dl == "?")[0]: nfalse += 1; false_pred[p[j]] += 1
cm = confusion_matrix(rows_t, rows_p, labels=CL + ["missed"])[:4]
e2e = {"cm_with_missed_col": cm.tolist(), "false_detections": nfalse, "false_detection_pred": false_pred}
for i, c in enumerate(CL):
    tp = cm[i, i]; fn = cm[i].sum() - tp; fp = cm[:, i].sum() - tp + false_pred[c]
    e2e[c] = dict(Se=float(tp / max(1, tp + fn)), PPV=float(tp / max(1, tp + fp)), support=int(cm[i].sum()))
R["DS2_end_to_end_detector"] = e2e
print("e2e", {c: (round(e2e[c]["Se"], 3), round(e2e[c]["PPV"], 3)) for c in CL}, "false det", nfalse, flush=True)

# ---------------- 5. intra-patient (leaky) protocol for contrast -----------------
Xa, ya, ga = stack(DS1 + DS2, "ann"); ma = np.isin(ya, CL); Xa, ya = Xa[ma], ya[ma]
tr, te = train_test_split(np.arange(len(ya)), test_size=0.3, random_state=42, stratify=ya)
for name, d in [("selected", DEPTH), ("unbounded_depth", None)]:
    p = rf(d, NTREE).fit(Xa[tr], ya[tr]).predict(Xa[te]); R[f"intra_{name}"] = metrics(ya[te], p)
    pi = rf(d, NTREE).fit(X1, y1).predict(stack(DS2, "ann")[0][np.isin(stack(DS2, "ann")[1], CL)])
    R[f"inter_{name}"] = metrics(stack(DS2, "ann")[1][np.isin(stack(DS2, "ann")[1], CL)], pi)
    print("intra", name, {c: (round(R[f"intra_{name}"][c]["Se"], 3), round(R[f"intra_{name}"][c]["PPV"], 3)) for c in CL},
          "| inter", {c: (round(R[f"inter_{name}"][c]["Se"], 3), round(R[f"inter_{name}"][c]["PPV"], 3)) for c in CL}, flush=True)

# ---------------- 6. C export + agreement + timing -----------------
info = export(final.m, os.path.join(HERE, "c", "forest_model.h"), FEAT[:NF]); R["forest_export"] = info
subprocess.run(["gcc", "-O2", "-DWITH_FOREST", "-I", os.path.join(HERE, "c"), "-o", os.path.join(HERE, "c", "ecg_host_cls"),
                os.path.join(HERE, "c", "host_main.c"), os.path.join(HERE, "c", "ecg_pipeline.c"), "-lm"], check=True)
agree, tot, tns = 0, 0, []
for r in DS2:
    det, F, cls, *_ , info2 = run(r, "det", exe=os.path.join(HERE, "c", "ecg_host_cls"))
    sk = final.predict(F); agree += int((np.array(final.classes_)[cls] == sk).sum()); tot += len(sk)
    tns.append(info2["stderr"])
R["c_vs_sklearn_agreement"] = agree / tot; R["c_timing_x86_stderr"] = tns
print("C/sklearn agreement", agree / tot)
json.dump(R, open(f"{OUT}/evaluation_v3.json", "w"), indent=1)
