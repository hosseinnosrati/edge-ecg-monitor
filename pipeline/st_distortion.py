"""Quantify morphological distortion of the causal (single-pass) conditioning chain relative to zero-phase filtering.
For every DS2 beat: ST level = mean(x[R+80ms..R+100ms]) - mean(x[R-80ms..R-60ms]) (PR baseline), in microvolts,
and RMS difference of the 250 ms beat window. Causal signal is advanced by the integer group delay (4 samples)."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
from common import load, clean, DS2, DS1, AAMI, causal_delay
from scipy import signal
fs = 360.0; d = int(round(causal_delay(fs)))
def st(x, r): return np.mean(x[r + 29:r + 36]) - np.mean(x[r - 29:r - 22])
res = {"delay": d, "per_class": {}}
dst, drms, cls = [], [], []
for rec in DS1 + DS2:
    x, ann, sym, _ = load(rec)
    zp = clean(x, fs, "zerophase"); ca = clean(x, fs, "causal_comp")
    # alternative: causal with 0.05 Hz high-pass (diagnostic-grade low cut-off)
    for r, s in zip(ann, sym):
        if r < 100 or r > len(x) - 100: continue
        dst.append(1000 * (st(ca, r) - st(zp, r)))
        w0, w1 = zp[r - 36:r + 54], ca[r - 36:r + 54]
        drms.append(1000 * np.sqrt(np.mean((w1 - w0) ** 2))); cls.append(AAMI[s])
dst, drms, cls = map(np.array, (dst, drms, cls))
for c in ["N", "S", "V", "F", "Q"]:
    m = cls == c
    if m.sum(): res["per_class"][c] = dict(n=int(m.sum()), st_diff_uV_median=float(np.median(dst[m])),
        st_absdiff_uV_p50=float(np.median(np.abs(dst[m]))), st_absdiff_uV_p95=float(np.percentile(np.abs(dst[m]), 95)),
        rms_uV_median=float(np.median(drms[m])), rms_uV_p95=float(np.percentile(drms[m], 95)))
m = np.isin(cls, list("NSVFQ"))
res["all"] = dict(n=int(m.sum()), st_absdiff_uV_p50=float(np.median(np.abs(dst))), st_absdiff_uV_p95=float(np.percentile(np.abs(dst), 95)),
                  frac_st_absdiff_gt_50uV=float(np.mean(np.abs(dst) > 50)), frac_gt_100uV=float(np.mean(np.abs(dst) > 100)),
                  rms_uV_median=float(np.median(drms)))
json.dump(res, open(os.path.join(HERE, "..", "results", "fixed", "st_distortion.json"), "w"), indent=1)
np.save(os.path.join(HERE, "..", "results", "fixed", "st_diff_uV.npy"), dst)
print(json.dumps(res, indent=1))
