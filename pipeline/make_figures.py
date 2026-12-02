"""Figures 2-4: filter response, example record, ST distortion. Figures 5-7 come from make_figures_results.py."""
import os, sys, json, numpy as np, joblib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common import load, clean, causal_delay, DS1, DS2, AAMI
from scipy import signal
FIG = os.path.join(ROOT, "paper", "figures"); os.makedirs(FIG, exist_ok=True)
RES = os.path.join(ROOT, "results", "fixed"); R = json.load(open(f"{RES}/evaluation_v3.json"))
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6, "savefig.bbox": "tight", "savefig.dpi": 300})
fs = 360.0; CL = ["N", "S", "V", "F"]

# Fig 2: frequency response, phase, group delay
bn, an = signal.iirnotch(60.0, 30.0, fs=fs); bb, ab = signal.butter(3, [0.5, 40.0], btype="band", fs=fs)
b, a = np.polymul(bn, bb), np.polymul(an, ab)
f = np.logspace(-2, np.log10(179), 4000); w, h = signal.freqz(b, a, worN=f, fs=fs)
def gdelay(sos_list, f):
    ph = np.zeros_like(f)
    for so in sos_list: ph += np.unwrap(np.angle(signal.sosfreqz(so, worN=f, fs=fs)[1]))
    return -np.gradient(ph, 2 * np.pi * f / fs)
SOS_N = signal.tf2sos(bn, an); SOS_B = signal.butter(3, [0.5, 40.0], btype="band", fs=fs, output="sos")
gd = gdelay([SOS_N, SOS_B], f)
sos005 = signal.butter(3, [0.05, 40.0], btype="band", fs=fs, output="sos")
b5, a5 = signal.sos2tf(sos005); b5, a5 = np.polymul(bn, b5), np.polymul(an, a5)
gd5 = gdelay([SOS_N, sos005], f)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.1))
ax[0].semilogx(f, 20 * np.log10(np.abs(h) + 1e-12), "k", lw=0.9, label="causal (single pass)")
ax[0].semilogx(f, 40 * np.log10(np.abs(h) + 1e-12), "C0--", lw=0.9, label="zero-phase (forward-backward)")
ax[0].set_ylim(-80, 5); ax[0].set_xlabel("Frequency (Hz)"); ax[0].set_ylabel("Magnitude (dB)"); ax[0].legend(frameon=False, fontsize=6)
ax[1].semilogx(f, np.unwrap(np.angle(signal.sosfreqz(SOS_N, worN=f, fs=fs)[1])) + np.unwrap(np.angle(signal.sosfreqz(SOS_B, worN=f, fs=fs)[1])), "k", lw=0.9); ax[1].semilogx(f, 0 * f, "C0--", lw=0.9)
ax[1].set_xlabel("Frequency (Hz)"); ax[1].set_ylabel("Phase (rad)")
ax[2].semilogx(f, 1000 * gd / fs, "k", lw=0.9, label="0.5 Hz high-pass")
ax[2].semilogx(f, 1000 * gd5 / fs, "C3", lw=0.9, label="0.05 Hz high-pass")
ax[2].axvspan(5, 15, color="0.85", lw=0); ax[2].set_ylim(-50, 1500)
ax[2].set_xlabel("Frequency (Hz)"); ax[2].set_ylabel("Group delay (ms)"); ax[2].legend(frameon=False, fontsize=6)
for k, l in enumerate("abc"): ax[k].set_title(f"({l})", loc="left", fontsize=8)
fig.tight_layout(); fig.savefig(f"{FIG}/fig2_filter_response.pdf"); plt.close(fig)

# Fig 3: example segment record 119 (PVCs) and 208: raw, zero-phase, causal (delay-compensated)
x, ann, sym, _ = load("119"); d = int(round(causal_delay(fs)))
zp = clean(x, fs, "zerophase"); ca = clean(x, fs, "causal_comp")
vb = [r for r, q in zip(ann, sym) if q == "V"]; s0 = int(vb[40] - 2.5 * fs); n = int(6 * fs); t = np.arange(n) / fs
fig, ax = plt.subplots(2, 1, figsize=(7.2, 3.0), sharex=True)
ax[0].plot(t, x[s0:s0 + n], color="0.5", lw=0.6, label="raw (MLII)"); ax[0].set_ylabel("mV"); ax[0].legend(frameon=False, loc="upper right", fontsize=6)
ax[1].plot(t, zp[s0:s0 + n], "C0", lw=0.8, label="zero-phase (offline)"); ax[1].plot(t, ca[s0:s0 + n], "k", lw=0.6, ls="--", label=f"causal, advanced by {d} samples")
for r, s in zip(ann, sym):
    if s0 <= r < s0 + n and s in AAMI: ax[1].text((r - s0) / fs, zp[r] + 0.25, AAMI[s], ha="center", fontsize=7, color="C3" if AAMI[s] == "V" else "k")
ax[1].set_ylabel("mV"); ax[1].set_xlabel("Time (s)"); ax[1].legend(frameon=False, loc="lower right", fontsize=6, ncol=2)
fig.tight_layout(); fig.savefig(f"{FIG}/fig3_example_119.pdf"); plt.close(fig)

# Fig 4: ST-level difference causal vs zero-phase, for 0.5 Hz and 0.05 Hz high-pass
def st(x, r): return np.mean(x[r + 29:r + 36]) - np.mean(x[r - 29:r - 22])
d05, d005, c_ = [], [], []
d5 = json.load(open(f"{RES}/st_distortion_005Hz.json"))["delay"]
for rec in DS1 + DS2:
    x, ann, sym, _ = load(rec)
    zp = clean(x, fs, "zerophase"); ca = clean(x, fs, "causal_comp")
    zp5 = signal.sosfiltfilt(sos005, signal.filtfilt(bn, an, x)); ca5 = signal.sosfilt(sos005, signal.lfilter(bn, an, x)); ca5 = np.concatenate([ca5[d5:], np.zeros(d5)])
    for r, s in zip(ann, sym):
        if 100 < r < len(x) - 100 and s in AAMI and AAMI[s] in CL:
            d05.append(1000 * (st(ca, r) - st(zp, r))); d005.append(1000 * (st(ca5, r) - st(zp5, r))); c_.append(AAMI[s])
d05, d005, c_ = map(np.array, (d05, d005, c_))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.1))
bins = np.linspace(-800, 800, 161)
for k, (dd, ttl) in enumerate([(d05, "0.5 Hz high-pass"), (d005, "0.05 Hz high-pass")]):
    for c, col in [("N", "0.4"), ("V", "C3")]:
        ax[k].hist(dd[c_ == c], bins=bins, density=True, histtype="step", color=col, lw=0.9, label=f"{c} beats")
    ax[k].axvspan(-50, 50, color="C0", alpha=0.12, lw=0); ax[k].set_xlabel(r"$\Delta$ST, causal $-$ zero-phase ($\mu$V)")
    ax[k].set_title(f"({'ab'[k]}) {ttl}", loc="left", fontsize=8); ax[k].legend(frameon=False, fontsize=6)
ax[0].set_ylabel("Density"); fig.tight_layout(); fig.savefig(f"{FIG}/fig4_st_distortion.pdf"); plt.close(fig)
