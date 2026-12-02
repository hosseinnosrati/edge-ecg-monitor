"""Rigorous re-evaluation: de Chazal inter-patient DS1->DS2, AAMI N/S/V/F, zero-phase vs causal,
annotated vs Pan-Tompkins R-peaks, repo-8 vs extended features; binary N-vs-V; intra-patient leakage.
Hyperparameters are FIXED a priori (paper: 50 trees, depth 6; code: depth 8). Nothing is tuned on DS2."""
import os, sys, json, itertools, numpy as np, joblib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
OUT = os.path.join(ROOT, "results"); CACHE = os.path.join(ROOT, "cache"); os.makedirs(CACHE, exist_ok=True)

def feats(rec, filt, pk):
    f = f"{CACHE}/{rec}_{filt}_{pk}.joblib"
    if not os.path.exists(f): joblib.dump(record_features(rec, filt, pk), f)
    return joblib.load(f)

def stack(recs, filt, pk, fs_):
    Xs, ys, gs, infos = [], [], [], {}
    for r in recs:
        X, Xe, y, info = feats(r, filt, pk); infos[r] = info
        Xs.append(np.hstack([X, Xe]) if fs_ == "ext" else X); ys.append(y); gs += [r] * len(y)
    return np.vstack(Xs), np.concatenate(ys), np.array(gs), infos

def model(depth=6, cw="balanced"):
    return RandomForestClassifier(n_estimators=50, max_depth=depth, class_weight=cw, random_state=42, n_jobs=-1)

def metrics(yt, yp, classes):
    cm = confusion_matrix(yt, yp, labels=classes); out = {"cm": cm.tolist(), "n": int(cm.sum()),
                                                          "acc": float(np.trace(cm) / cm.sum())}
    for i, c in enumerate(classes):
        tp = cm[i, i]; fn = cm[i].sum() - tp; fp = cm[:, i].sum() - tp; tn = cm.sum() - tp - fn - fp
        out[c] = dict(Se=float(tp / max(1, tp + fn)), PPV=float(tp / max(1, tp + fp)),
                      Sp=float(tn / max(1, tn + fp)), support=int(cm[i].sum()))
    return out

def fit_eval(Xtr, ytr, Xte, yte, classes, depth=6, cw="balanced"):
    mtr, mte = np.isin(ytr, classes), np.isin(yte, classes)
    sc = StandardScaler().fit(Xtr[mtr]); m = model(depth, cw).fit(sc.transform(Xtr[mtr]), ytr[mtr])
    res = metrics(yte[mte], m.predict(sc.transform(Xte[mte])), classes)
    d = [e.tree_.max_depth for e in m.estimators_]
    res["model"] = dict(depth=depth, class_weight=cw, n_train=int(mtr.sum()),
                        total_nodes=int(sum(e.tree_.node_count for e in m.estimators_)),
                        tree_depth_mean=float(np.mean(d)))
    return res, (sc, m)

R = {}
for filt, pk, fs_ in itertools.product(["zerophase", "causal_comp", "causal_raw"], ["annot", "pt"], ["repo8", "ext"]):
    Xtr, ytr, _, itr = stack(DS1, filt, pk, fs_); Xte, yte, _, ite = stack(DS2, filt, pk, fs_)
    key = f"inter|{filt}|{pk}|{fs_}"
    r4, mdl = fit_eval(Xtr, ytr, Xte, yte, CLASSES)
    rb, _ = fit_eval(Xtr, ytr, Xte, yte, ["N", "V"])
    R[key] = {"4class_d6_bal": r4, "NV_d6_bal": rb,
              "Q_test_beats_excluded": int((yte == "Q").sum()), "unmatched_det_test": int((yte == "?").sum())}
    if pk == "pt":
        det = {k: sum(v[k] for v in ite.values()) for k in ("n_ref", "tp", "n_det")}
        det["Se"] = det["tp"] / det["n_ref"]; det["PPV"] = det["tp"] / det["n_det"]; R[key]["qrs_detection_DS2"] = det
    if filt == "zerophase" and pk == "annot":
        R[key]["4class_d8_bal"] = fit_eval(Xtr, ytr, Xte, yte, CLASSES, 8)[0]
        R[key]["4class_d6_unweighted"] = fit_eval(Xtr, ytr, Xte, yte, CLASSES, 6, None)[0]
        R[key]["NV_d8_unweighted(code config)"] = fit_eval(Xtr, ytr, Xte, yte, ["N", "V"], 8, None)[0]
        joblib.dump(mdl, f"{OUT}/model_inter_{fs_}_d6.joblib")
    print(key, "4cls acc %.3f" % r4["acc"], {c: (round(r4[c]["Se"], 3), round(r4[c]["PPV"], 3)) for c in CLASSES},
          "| NV Se %.3f Sp %.3f PPV %.3f" % (rb["V"]["Se"], rb["V"]["Sp"], rb["V"]["PPV"]), flush=True)

# Intra-patient (leaky) protocol: all 44 records pooled, random stratified 70/30 beat split
for fs_ in ["repo8", "ext"]:
    X, y, g, _ = stack(DS1 + DS2, "zerophase", "annot", fs_)
    m = np.isin(y, CLASSES); X, y = X[m], y[m]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    r4 = fit_eval(Xtr, ytr, Xte, yte, CLASSES)[0]; rb = fit_eval(Xtr, ytr, Xte, yte, ["N", "V"])[0]
    R[f"intra|zerophase|annot|{fs_}"] = {"4class_d6_bal": r4, "NV_d6_bal": rb}
    print("intra", fs_, "4cls acc %.3f" % r4["acc"], {c: (round(r4[c]["Se"], 3), round(r4[c]["PPV"], 3)) for c in CLASSES},
          "| NV Se %.3f Sp %.3f" % (rb["V"]["Se"], rb["V"]["Sp"]))
R["causal_group_delay_samples_5_15Hz"] = causal_delay(360.0)
json.dump(R, open(f"{OUT}/02_evaluation.json", "w"), indent=1)
