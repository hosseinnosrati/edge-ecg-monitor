"""Shared pipeline: data loading, filtering variants, repo feature extraction, AAMI labels."""
import os, sys, numpy as np, wfdb
from scipy import signal, stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "legacy"))
from src.dsp.filters import clean_ecg                    # repo: filtfilt notch(60Hz,Q30)+Butter3 0.5-40
from src.dsp.pan_tompkins import PanTompkinsDetector     # repo detector (unchanged)
from src.features.hrv import extract_beat_features       # repo 8 features (unchanged)
from src.models.classifier import FEATURE_NAMES
D = os.path.join(ROOT, "data/mitdb/mit-bih-arrhythmia-database-1.0.0")

DS1 = "101 106 108 109 112 114 115 116 118 119 122 124 201 203 205 207 208 209 215 220 223 230".split()
DS2 = "100 103 105 111 113 117 121 123 200 202 210 212 213 214 219 221 222 228 231 232 233 234".split()
AAMI = {**{s: "N" for s in "NLRej"}, **{s: "S" for s in "AaJS"}, **{s: "V" for s in "VE"},
        "F": "F", **{s: "Q" for s in "/fQ"}}
CLASSES = ["N", "S", "V", "F"]

def load(rec):
    r = wfdb.rdrecord(f"{D}/{rec}"); a = wfdb.rdann(f"{D}/{rec}", "atr")
    ch = r.sig_name.index("MLII") if "MLII" in r.sig_name else 0   # rec 114 has MLII on channel 1
    keep = np.array([s in AAMI for s in a.symbol])                   # beat annotations only
    return r.p_signal[:, ch], a.sample[keep], np.array(a.symbol)[keep], float(r.fs)

def _filters(fs, f0=60.0):
    bn, an = signal.iirnotch(f0, 30.0, fs=fs)
    bb, ab = signal.butter(3, [0.5, 40.0], btype="band", fs=fs)
    return (bn, an), (bb, ab)

def causal_delay(fs, band=(5.0, 15.0)):
    """Group delay (samples) of the causal notch+bandpass cascade, averaged over the QRS band."""
    (bn, an), (bb, ab) = _filters(fs)
    w = np.linspace(*band, 64)
    _, g1 = signal.group_delay((bn, an), w=w, fs=fs); _, g2 = signal.group_delay((bb, ab), w=w, fs=fs)
    return float(np.mean(g1 + g2))

def clean(x, fs, mode):
    if mode == "zerophase":
        return clean_ecg(x, fs=fs, powerline_freq=60.0)
    (bn, an), (bb, ab) = _filters(fs)
    zi = signal.lfilter_zi(bn, an) * x[0]
    y, _ = signal.lfilter(bn, an, x, zi=zi)
    y, _ = signal.lfilter(bb, ab, y, zi=signal.lfilter_zi(bb, ab) * y[0])
    if mode == "causal_raw":       # single pass, no compensation (morphology shifted by group delay)
        return y
    d = int(round(causal_delay(fs)))          # causal + constant group-delay compensation:
    return np.concatenate([y[d:], np.zeros(d)])  # equivalent to emitting decisions d samples (~ms) later

def match(det, ref, tol):
    """EC57-style beat matching: each reference beat matched to nearest detection within tol samples."""
    j = np.searchsorted(det, ref); out = -np.ones(len(ref), int)
    used = np.zeros(len(det), bool)
    for i, r in enumerate(ref):
        best, bd = -1, tol + 1
        for k in (j[i] - 1, j[i]):
            if 0 <= k < len(det) and not used[k] and abs(det[k] - r) < bd:
                best, bd = k, abs(det[k] - r)
        if best >= 0: out[i] = best; used[best] = True
    return out

def ext_features(sig, peaks, fs, base):
    """Pre-specified extended (still MCU-cheap, causal) features appended to repo-8."""
    rr = np.diff(peaks) / fs * 1000.0
    out = []
    pre, post = int(0.1 * fs), int(0.15 * fs)
    for bf in base:
        i = bf["beat_index"]; r = peaks[i]
        w = sig[r - pre: r + post]; w = w - np.median(w)
        prev = rr[max(0, i - 10):i]                       # causal local average of previous <=10 RR
        loc = np.mean(prev) if len(prev) else rr[i - 1]
        morph = w[::9][:10]                               # 10 samples, 25 ms apart (-100..+125 ms)
        out.append([rr[i - 1] / loc, rr[i] / loc, loc, stats.skew(w), stats.kurtosis(w), *morph])
    return np.array(out, np.float32)

def record_features(rec, filt="zerophase", peaks_src="annot"):
    x, ann, sym, fs = load(rec)
    sig = clean(x, fs, filt)
    info = {}
    if peaks_src == "annot":
        peaks, lab = ann, sym
    else:
        det, _ = PanTompkinsDetector(fs).detect_peaks(sig)
        m = match(det, ann, int(0.15 * fs))
        info = dict(n_ref=len(ann), tp=int((m >= 0).sum()), n_det=len(det))
        peaks = det
        lab = np.array(["?"] * len(det), object)
        lab[m[m >= 0]] = sym[m >= 0]                      # unmatched detections -> '?' (false beats)
    base = extract_beat_features(sig, peaks, fs=fs)
    X = np.array([[b[f] for f in FEATURE_NAMES] for b in base], np.float32)
    Xe = ext_features(sig, peaks, fs, base)
    y = np.array([AAMI.get(lab[b["beat_index"]], "?") for b in base])
    return X, Xe, y, info
