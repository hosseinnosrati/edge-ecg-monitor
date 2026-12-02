"""Reproduce the repo's original evaluation exactly (records 100+119, random 70/30 beat split)."""
import sys, os, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "legacy"))
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from src.dsp.filters import clean_ecg
from src.features.hrv import extract_beat_features
from src.models.classifier import EdgeArrhythmiaClassifier, FEATURE_NAMES
import wfdb
D = os.path.join(ROOT, "data/mitdb/mit-bih-arrhythmia-database-1.0.0")
X, y, recs = [], [], []
for rec in ["100", "119"]:
    r = wfdb.rdrecord(f"{D}/{rec}"); a = wfdb.rdann(f"{D}/{rec}", "atr")
    sig = clean_ecg(r.p_signal[:, 0], fs=r.fs, powerline_freq=60.0)
    for bf in extract_beat_features(sig, a.sample, fs=r.fs):  # NOTE: repo passes ALL annotations (incl. non-beat '+')
        s = a.symbol[bf["beat_index"]]
        if s in "NLR": lab = 0
        elif s in "VE": lab = 1
        else: continue
        X.append([bf[f] for f in FEATURE_NAMES]); y.append(lab); recs.append(rec)
X = np.array(X, np.float32); y = np.array(y)
print("total", len(y), "N", (y == 0).sum(), "V", (y == 1).sum())
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
clf = EdgeArrhythmiaClassifier(50, 8); clf.fit(Xtr, ytr)
cm = confusion_matrix(yte, clf.predict(Xte)); print("test", len(yte), "\n", cm)
tn, fp, fn, tp = cm.ravel()
res = dict(total=int(len(y)), N=int((y == 0).sum()), V=int((y == 1).sum()), test=int(len(yte)),
           cm=cm.tolist(), Se=tp / (tp + fn), Sp=tn / (tn + fp), PPV=tp / (tp + fp))
# V beats per record
for rec in ["100", "119"]:
    m = np.array(recs) == rec; print(rec, "N", (y[m] == 0).sum(), "V", (y[m] == 1).sum())
# Also: does the shipped joblib model classify the full record 119 perfectly?
ship = EdgeArrhythmiaClassifier.load(os.path.join(ROOT, "legacy/models/edge_classifier.joblib"))
m = np.array(recs) == "119"; cm119 = confusion_matrix(y[m], ship.predict(X[m])); print("shipped model on full rec 119:\n", cm119)
res["shipped_model_full_119_cm"] = cm119.tolist()
d = [e.tree_.max_depth for e in ship.model.estimators_]
res["shipped_tree_depth_min_max_mean"] = [int(min(d)), int(max(d)), float(np.mean(d))]
res["shipped_total_nodes"] = int(sum(e.tree_.node_count for e in ship.model.estimators_))
json.dump(res, open(os.path.join(ROOT, "results/01_reproduce_original.json"), "w"), indent=1, default=float)
print(res)
