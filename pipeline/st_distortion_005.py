"""Same ST analysis for a causal chain with 0.05 Hz high-pass (AHA diagnostic low cut-off) vs its zero-phase twin."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
from common import load, DS1, DS2, AAMI
from scipy import signal
fs = 360.0
bn, an = signal.iirnotch(60.0, 30.0, fs=fs); sos = signal.butter(3, [0.05, 40.0], btype="band", fs=fs, output="sos")
w = np.linspace(5, 15, 64); _, g1 = signal.group_delay((bn, an), w=w, fs=fs)
_, g2 = signal.group_delay(signal.sos2tf(sos), w=w, fs=fs); d = int(round(np.mean(g1 + g2)))
def st(x, r): return np.mean(x[r + 29:r + 36]) - np.mean(x[r - 29:r - 22])
dst, cls = [], []
for rec in DS1 + DS2:
    x, ann, sym, _ = load(rec)
    zp = signal.sosfiltfilt(sos, signal.filtfilt(bn, an, x))
    ca = signal.sosfilt(sos, signal.lfilter(bn, an, x)); ca = np.concatenate([ca[d:], np.zeros(d)])
    for r, s in zip(ann, sym):
        if 100 < r < len(x) - 100: dst.append(1000 * (st(ca, r) - st(zp, r))); cls.append(AAMI[s])
dst, cls = np.array(dst), np.array(cls)
res = dict(delay=d, st_absdiff_uV_p50=float(np.median(np.abs(dst))), st_absdiff_uV_p95=float(np.percentile(np.abs(dst), 95)),
           frac_gt_50uV=float(np.mean(np.abs(dst) > 50)), frac_gt_100uV=float(np.mean(np.abs(dst) > 100)),
           per_class={c: dict(n=int((cls == c).sum()), p50=float(np.median(np.abs(dst[cls == c]))), p95=float(np.percentile(np.abs(dst[cls == c]), 95))) for c in "NSVF"})
json.dump(res, open(os.path.join(HERE, "..", "results", "fixed", "st_distortion_005Hz.json"), "w"), indent=1); print(res)
