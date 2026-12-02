"""Run the C pipeline on MIT-BIH records and return features + AAMI labels.
modes: 'det'  - causal Pan-Tompkins detector (end-to-end)
       'ann'  - annotated R-peak positions (shifted by the causal conditioning delay) as fiducials
       'zp_ann' - zero-phase (filtfilt) pre-conditioned signal, annotated fiducials (filter bypassed in C)"""
import os, sys, subprocess, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from common import load, AAMI, causal_delay, match, DS1, DS2
from scipy import signal
HERE = os.path.dirname(os.path.abspath(__file__)); TMP = os.path.join(HERE, "..", "cache_c"); os.makedirs(TMP, exist_ok=True)
FEAT = ["pre_rr", "post_rr", "pre_post_ratio", "pre_rr_norm", "post_rr_norm", "local_rr", "amplitude", "energy",
        "variance", "width30", "skewness", "kurtosis", "m_-100ms", "m_-58ms", "m_-17ms", "m_+25ms", "m_+67ms", "m_+108ms",
        "rr_diff", "pre_rr_dev", "amp_over_width", "template_corr",
        "amp_ratio_tmpl", "energy_ratio_tmpl", "width_diff_tmpl", "resid_tmpl",
        "p_amp", "pr_ms", "p_corr", "p_amp_ratio", "pr_diff", "pseg_energy_ratio", "pre_rr_long", "pre_rr_prev"]
DELAY = int(round(causal_delay(360.0)))

def run(rec, mode, exe=os.path.join(HERE, "c", "ecg_host")):
    x, ann, sym, fs = load(rec)
    lab = np.array([AAMI[s] for s in sym])
    sigf = f"{TMP}/{rec}_{mode}.f32"
    args = [exe, sigf]
    if mode == "zp_ann":
        bn, an = signal.iirnotch(60.0, 30.0, fs=fs); bb, ab = signal.butter(3, [0.5, 40.0], btype="band", fs=fs)
        signal.filtfilt(bb, ab, signal.filtfilt(bn, an, x)).astype(np.float32).tofile(sigf); args.append("--bypass")
        pos = ann
    else:
        x.astype(np.float32).tofile(sigf); pos = ann + DELAY
    if mode in ("ann", "zp_ann"):
        af = f"{TMP}/{rec}_{mode}.i32"; pos.astype(np.int32).tofile(af); args.append(af)
    p = subprocess.run(args, capture_output=True, text=True, check=True)
    rows = np.array([l.split(",") for l in p.stdout.strip().splitlines()], float)
    r = rows[:, 0].astype(int); F = rows[:, 1:1 + len(FEAT)].astype(np.float32); cls = rows[:, -1].astype(int)
    info = dict(stderr=p.stderr.strip())
    if mode == "det":
        return r, F, cls, ann, lab, info
    idx = np.searchsorted(pos, r); assert np.all(pos[idx] == r)
    return r, F, cls, ann, lab[idx], info
