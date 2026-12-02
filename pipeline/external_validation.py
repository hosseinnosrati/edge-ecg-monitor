"""External validation on INCART (lead II, 257 Hz, 50 Hz mains) and MIT-BIH SVDB (ECG1, 128 Hz, 60 Hz mains).
Signals are resampled to 360 Hz (polyphase), annotations rescaled. Models: (i) DS1-only final model; (ii) the same
configuration retrained on DS1+DS2 (all 44 MIT-BIH records). No parameter is tuned on the external data."""
import os, sys, glob, json, subprocess, numpy as np, joblib, wfdb
from math import gcd
from scipy import signal
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common import DS1, DS2, match
from evaluate_fixed_lib import stack, metrics, CL
from cv_design_v3 import FSETS
from sklearn.ensemble import RandomForestClassifier
AAMI = {**{s: "N" for s in "NLRejnB"}, **{s: "S" for s in "AaJS"}, **{s: "V" for s in "VE"}, "F": "F", **{s: "Q" for s in "/fQ"}}
COLS = FSETS["C34_all"]; DEPTH = 4; TMP = os.path.join(ROOT, "cache_ext"); os.makedirs(TMP, exist_ok=True)
DBS = {"INCART": dict(path=f"{ROOT}/data/incartdb", pat="I*.hea", lead="II", mains=50),
       "SVDB": dict(path=f"{ROOT}/data/svdb", pat="*.hea", lead="ECG1", mains=60)}
EXE = {50: os.path.join(HERE, "c", "ecg_host50"), 60: os.path.join(HERE, "c", "ecg_host")}
def delay(f0, fs=360.0):
    bn, an = signal.iirnotch(f0, 30.0, fs=fs); bb, ab = signal.butter(3, [0.5, 40.0], btype="band", fs=fs)
    w = np.linspace(5, 15, 64); return int(round(np.mean(signal.group_delay((bn, an), w=w, fs=fs)[1] + signal.group_delay((bb, ab), w=w, fs=fs)[1])))

def rf_fit(X, y):
    cls, cnt = np.unique(y, return_counts=True); w = {c: float(np.sqrt(len(y) / (len(cls) * n))) for c, n in zip(cls, cnt)}
    return RandomForestClassifier(50, max_depth=DEPTH, class_weight=w, random_state=42, n_jobs=-1).fit(X[:, COLS], y)

def run_record(db, rec, cfg, mode):
    f = f"{TMP}/{db}_{rec}_{mode}.joblib"
    if os.path.exists(f): return joblib.load(f)
    r = wfdb.rdrecord(f"{cfg['path']}/{rec}"); a = wfdb.rdann(f"{cfg['path']}/{rec}", "atr")
    x = r.p_signal[:, r.sig_name.index(cfg["lead"])]; x = np.nan_to_num(x)
    fs = int(r.fs); g = gcd(360, fs); up, down = 360 // g, fs // g
    x360 = signal.resample_poly(x, up, down).astype(np.float32)
    keep = np.array([s in AAMI for s in a.symbol]); ann = np.round(a.sample[keep] * 360.0 / fs).astype(np.int64)
    lab = np.array([AAMI[s] for s in np.array(a.symbol)[keep]])
    sigf = f"{TMP}/{db}_{rec}.f32"; x360.tofile(sigf); args = [EXE[cfg["mains"]], sigf]
    d = delay(cfg["mains"])
    if mode == "ann":
        pos = ann + d; af = f"{TMP}/{db}_{rec}.i32"; pos.astype(np.int32).tofile(af); args.append(af)
    out = subprocess.run(args, capture_output=True, text=True, check=True).stdout.strip().splitlines()
    rows = np.array([l.split(",") for l in out], float); rr = rows[:, 0].astype(int); F = rows[:, 1:35].astype(np.float32)
    if mode == "ann":
        idx = np.searchsorted(pos, rr); res = (rr, F, lab[idx], ann, lab)
    else:
        res = (rr, F, None, ann, lab)
    joblib.dump(res, f); return res

if __name__ == "__main__":
    X1, y1, _ = stack(DS1, "ann"); X2, y2, _ = stack(DS2, "ann")
    m1, m2 = np.isin(y1, CL), np.isin(y2, CL)
    models = {"DS1": rf_fit(X1[m1], y1[m1]), "DS1+DS2": rf_fit(np.vstack([X1[m1], X2[m2]]), np.concatenate([y1[m1], y2[m2]]))}
    chk = metrics(y2[m2], models["DS1"].predict(X2[m2][:, COLS])); print("DS2 check", {c: (round(chk[c]["Se"], 3), round(chk[c]["PPV"], 3)) for c in CL}, flush=True)
    R = {}
    for db, cfg in DBS.items():
        recs = sorted(os.path.basename(h)[:-4] for h in glob.glob(f"{cfg['path']}/{cfg['pat']}"))
        Xa, ya, det_tot = [], [], dict(n_ref=0, tp=0, n_det=0); e2e_t, e2e_p, fdet = [], [], {c: 0 for c in CL}
        cnt = {}
        for rec in recs:
            rr, F, lab, ann, labs = run_record(db, rec, cfg, "ann"); Xa.append(F); ya.append(lab)
            det, Fd, _, ann, labs = run_record(db, rec, cfg, "det"); mm = match(det - 3, ann, 54)
            det_tot["n_ref"] += len(ann); det_tot["tp"] += int((mm >= 0).sum()); det_tot["n_det"] += len(det)
            pd_ = models['DS1+DS2'].predict(Fd[:, COLS])
            for i in np.where(np.isin(labs, CL))[0]:
                if mm[i] >= 0:
                    e2e_t.append(labs[i]); e2e_p.append(pd_[mm[i]] if mm[i] < len(pd_) else "missed")
                else:
                    e2e_t.append(labs[i]); e2e_p.append("missed")
            for j in set(range(len(det))) - set(mm[mm >= 0]):
                if j < len(pd_): fdet[pd_[j]] += 1
        Xa, ya = np.vstack(Xa), np.concatenate(ya); m = np.isin(ya, CL)
        R[db] = {"records": len(recs), "class_counts": {c: int((ya == c).sum()) for c in CL + ["Q"]},
                 "detection": {**det_tot, "Se": det_tot["tp"] / det_tot["n_ref"], "PPV": det_tot["tp"] / det_tot["n_det"]}}
        for name, mdl in models.items():
            R[db][f"ann_{name}"] = metrics(ya[m], mdl.predict(Xa[m][:, COLS]))
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(e2e_t, e2e_p, labels=CL + ["missed"])[:4]; e = {"cm_with_missed_col": cm.tolist(), "false_detection_pred": fdet}
        for i, c in enumerate(CL):
            tp = cm[i, i]; e[c] = dict(Se=float(tp / max(1, cm[i].sum())), PPV=float(tp / max(1, cm[:, i].sum() - tp + fdet[c] + tp)))
        R[db]["e2e_DS1+DS2"] = e
        print(db, R[db]["class_counts"], "det Se %.4f +P %.4f" % (R[db]["detection"]["Se"], R[db]["detection"]["PPV"]))
        for k in ["ann_DS1", "ann_DS1+DS2", "e2e_DS1+DS2"]:
            print("  ", k, {c: (round(100 * R[db][k][c]["Se"], 1), round(100 * R[db][k][c]["PPV"], 1)) for c in CL}, flush=True)
    json.dump(R, open(f"{ROOT}/results/fixed/external_validation.json", "w"), indent=1)
