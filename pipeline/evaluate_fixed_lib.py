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

def rf(depth, ntree, cw="balanced", seed=42):
    return RandomForestClassifier(n_estimators=ntree, max_depth=depth, class_weight=cw, random_state=seed, n_jobs=-1)

