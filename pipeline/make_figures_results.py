"""Figures 5-7: confusion matrices, intra- vs inter-patient comparison, feature importance (needs the model written by evaluate_v3.py)."""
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

# Fig 5: confusion matrices
def cmplot(ax, cm, rows, cols, title):
    cm = np.array(cm, float); rn = cm / cm.sum(1, keepdims=True)
    ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{int(cm[i, j])}\n({100 * rn[i, j]:.1f}%)", ha="center", va="center", fontsize=6, color="w" if rn[i, j] > 0.6 else "k")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols); ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Reference"); ax.set_title(title, loc="left", fontsize=8)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
cmplot(ax[0], R["DS2_ann"]["cm"], CL, CL, "(a) causal chain, reference fiducials")
cmplot(ax[1], R["DS2_end_to_end_detector"]["cm_with_missed_col"], CL, CL + ["missed"], "(b) end-to-end with causal detector")
fig.tight_layout(); fig.savefig(f"{FIG}/fig5_confusion.pdf"); plt.close(fig)

# Fig 6: intra- vs inter-patient
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.2))
conf = [("intra_unbounded_depth", "intra-patient, unbounded depth"), ("intra_selected", "intra-patient, depth 4"),
        ("inter_unbounded_depth", "inter-patient, unbounded depth"), ("inter_selected", "inter-patient, depth 4")]
for k, met in enumerate(["Se", "PPV"]):
    for j, (key, lab) in enumerate(conf):
        ax[k].bar(np.arange(4) + (j - 1.5) * 0.2, [100 * R[key][c][met] for c in CL], 0.2, label=lab, color=["C1", "C8", "C0", "C9"][j])
    ax[k].set_xticks(range(4)); ax[k].set_xticklabels(CL); ax[k].set_ylim(0, 105); ax[k].set_ylabel(("Sensitivity" if met == "Se" else "Positive predictivity") + " (%)")
    ax[k].set_title(f"({'ab'[k]})", loc="left", fontsize=8)
ax[1].legend(frameon=False, fontsize=6, loc="lower left"); fig.tight_layout(); fig.savefig(f"{FIG}/fig6_intra_vs_inter.pdf"); plt.close(fig)

# Fig 7: feature importance
fi = sorted(R["feature_importance"].items(), key=lambda kv: kv[1])
fig, ax = plt.subplots(figsize=(3.5, 3.3)); ax.barh([k.replace("_", r"\_") if False else k for k, _ in fi], [v for _, v in fi], color="0.35")
ax.set_xlabel("Mean decrease in impurity"); ax.tick_params(axis="y", labelsize=6); fig.tight_layout(); fig.savefig(f"{FIG}/fig7_importance.pdf"); plt.close(fig)
print("figures written")
