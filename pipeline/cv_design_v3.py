"""DS1-only design selection including atrial (P-wave / PR) features. Leave-2-records-out CV (11 folds)."""
import os, sys, json, itertools, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from evaluate_fixed_lib import stack, metrics, CL
from common import DS1
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
FSETS = {"A22": list(range(22)), "B30_atrial": list(range(22)) + list(range(26, 34)), "C34_all": list(range(34))}
if __name__ == "__main__":
    X, y, g = stack(DS1, "ann"); m = np.isin(y, CL); X, y, g = X[m], y[m], g[m]
    res = {}
    for fs, wn, depth in itertools.product(FSETS, ["sqrt", "balanced"], [4, 6, 8]):
        cols = FSETS[fs]; pred = np.empty(len(y), object)
        for tr, te in GroupKFold(11).split(X, y, g):
            cls, cnt = np.unique(y[tr], return_counts=True)
            w = {c: float((len(y[tr]) / (len(cls) * n)) ** (0.5 if wn == "sqrt" else 1.0)) for c, n in zip(cls, cnt)}
            pred[te] = RandomForestClassifier(50, max_depth=depth, class_weight=w, random_state=42, n_jobs=-1).fit(X[tr][:, cols], y[tr]).predict(X[te][:, cols])
        mm = metrics(y, pred); k = f"{fs}|{wn}|d{depth}"
        res[k] = dict(macroF1=float(np.mean([mm[c]["F1"] for c in CL])), **{c: dict(Se=mm[c]["Se"], PPV=mm[c]["PPV"], F1=mm[c]["F1"]) for c in CL})
        print(k, round(res[k]["macroF1"], 4), {c: (round(mm[c]["Se"], 3), round(mm[c]["PPV"], 3)) for c in CL}, flush=True)
    json.dump(res, open(os.path.join(HERE, "..", "results", "fixed", "cv_design_v3.json"), "w"), indent=1)
