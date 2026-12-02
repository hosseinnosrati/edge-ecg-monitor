"""Generate LaTeX tables from measured JSON results (no hand-typed numbers)."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "scripts"))
T = os.path.join(ROOT, "paper", "tables"); os.makedirs(T, exist_ok=True)
R = json.load(open(f"{ROOT}/results/fixed/evaluation_v3.json")); E = json.load(open(f"{ROOT}/results/02_evaluation.json"))
O = json.load(open(f"{ROOT}/results/01_reproduce_original.json"))
S05 = json.load(open(f"{ROOT}/results/fixed/st_distortion.json")); S005 = json.load(open(f"{ROOT}/results/fixed/st_distortion_005Hz.json"))
EN = json.load(open(f"{ROOT}/results/fixed/energy_model_v2.json")); CS = json.load(open(f"{ROOT}/results/fixed/cycle_sim.json")); CC = json.load(open(f"{ROOT}/results/fixed/compare_and_ci.json")); EX = json.load(open(f"{ROOT}/results/fixed/external_validation.json")); STK = json.load(open(f"{ROOT}/pipeline/mcu_build/stack_static.json"))
CL = ["N", "S", "V", "F"]; p = lambda v: f"{100 * v:.1f}"
def w(name, s): open(f"{T}/{name}.tex", "w").write(s)

from evaluate_fixed_lib import stack
from common import DS1, DS2
cnt = {}
for n, recs in [("DS1", DS1), ("DS2", DS2)]:
    _, y, _ = stack(recs, "ann"); cnt[n] = {c: int((y == c).sum()) for c in CL + ["Q"]}
w("tab_dataset", "\\begin{tabular}{lrrrrrr}\n\\toprule\nSet & N & S & V & F & Q (excluded) & Total (N--F)\\\\\n\\midrule\n" +
  "".join(f"{n} & {' & '.join(str(cnt[n][c]) for c in CL)} & {cnt[n]['Q']} & {sum(cnt[n][c] for c in CL)}\\\\\n" for n in ["DS1", "DS2"]) +
  "\\bottomrule\n\\end{tabular}\n")

dd = [R["detection_DS1"], R["detection_DS2"], R["detection_all44"]]
w("tab_detection", "\\begin{tabular}{lrrrrrr}\n\\toprule\nSet & Reference beats & TP & FN & FP & Se (\\%) & $+P$ (\\%)\\\\\n\\midrule\n" +
  "".join(f"{n} & {d['n_ref']} & {d['tp']} & {d['fn']} & {d['fp']} & {100*d['Se']:.2f} & {100*d['PPV']:.2f}\\\\\n" for n, d in zip(["DS1", "DS2", "All 44"], dd)) +
  "\\bottomrule\n\\end{tabular}\n")

def row(lbl, d, ci=None):
    cells = []
    for c in CL:
        cells += [p(d[c]["Se"]), p(d[c]["PPV"])]
    return f"{lbl} & {p(d['acc']) if 'acc' in d else '--'} & " + " & ".join(cells) + "\\\\\n"
e2e = dict(R["DS2_end_to_end_detector"]); cm = np.array(e2e["cm_with_missed_col"]); e2e["acc"] = np.trace(cm[:, :4]) / (cm.sum() + e2e["false_detections"])
hdr = "\\begin{tabular}{lrrrrrrrrr}\n\\toprule\n & & \\multicolumn{2}{c}{N} & \\multicolumn{2}{c}{S} & \\multicolumn{2}{c}{V} & \\multicolumn{2}{c}{F}\\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\nConfiguration & Acc & Se & $+P$ & Se & $+P$ & Se & $+P$ & Se & $+P$\\\\\n\\midrule\n"
w("tab_main", hdr + row("Causal chain (C), reference fiducials", R["DS2_ann"]) + row("Zero-phase chain, reference fiducials", R["DS2_zp_ann"]) +
  row("Causal chain (C), causal detector (end-to-end)$^a$", e2e) + "\\bottomrule\n\\end{tabular}\n")
ci = R["DS2_ann"]["CI95"]
w("tab_ci", "\\begin{tabular}{lcc}\n\\toprule\nClass & Se, 95\\% CI (\\%) & $+P$, 95\\% CI (\\%)\\\\\n\\midrule\n" +
  "".join(f"{c} & {p(R['DS2_ann'][c]['Se'])} [{p(ci[c]['Se'][0])}, {p(ci[c]['Se'][1])}] & {p(R['DS2_ann'][c]['PPV'])} [{p(ci[c]['PPV'][0])}, {p(ci[c]['PPV'][1])}]\\\\\n" for c in CL) +
  "\\bottomrule\n\\end{tabular}\n")

b1, b2 = R["DS2_ann"]["binary_NV"], R["DS2_zp_ann"]["binary_NV"]; oc = E["inter|zerophase|annot|repo8"]["NV_d8_unweighted(code config)"]["V"]
def brow(l, v, extra=""): return f"{l} & {p(v['Se'])} & {p(v['Sp'])} & {p(v['PPV'])}{extra}\\\\\n"
w("tab_binary", "\\begin{tabular}{llrrr}\n\\toprule\nProtocol & Pipeline & Se (\\%) & Sp (\\%) & $+P$ (\\%)\\\\\n\\midrule\n" +
  f"Random beat split, records 100 and 119 & original (as submitted) & {p(O['Se'])} & {p(O['Sp'])} & {p(O['PPV'])}\\\\\n" +
  brow("DS1$\\rightarrow$DS2 & original 8 features, depth 8", oc) +
  brow("DS1$\\rightarrow$DS2 & proposed, zero-phase", b2["V"]) + brow("DS1$\\rightarrow$DS2 & proposed, causal (C)", b1["V"]) +
  "\\bottomrule\n\\end{tabular}\n")

def irow(l, k): d = R[k]; return f"{l} & {p(d['acc'])} & " + " & ".join(f"{p(d[c]['Se'])} & {p(d[c]['PPV'])}" for c in CL) + "\\\\\n"
w("tab_leakage", hdr.replace("Configuration", "Protocol / model") + irow("Intra-patient, depth 4", "intra_selected") + irow("Intra-patient, unbounded depth", "intra_unbounded_depth") +
  irow("Inter-patient, depth 4", "inter_selected") + irow("Inter-patient, unbounded depth", "inter_unbounded_depth") + "\\bottomrule\n\\end{tabular}\n")

def orow(l, k):
    d = E[k]["4class_d6_bal"]; return f"{l} & {p(d['acc'])} & " + " & ".join(f"{p(d[c]['Se'])} & {p(d[c]['PPV'])}" for c in CL) + "\\\\\n"
w("tab_original_features", hdr.replace("Configuration", "Conditioning / fiducials") + orow("Zero-phase / reference", "inter|zerophase|annot|repo8") +
  orow("Causal, delay-compensated / reference", "inter|causal_comp|annot|repo8") + orow("Causal, uncompensated / reference", "inter|causal_raw|annot|repo8") +
  orow("Zero-phase / original detector", "inter|zerophase|pt|repo8") + "\\bottomrule\n\\end{tabular}\n")

cv = json.load(open(f"{ROOT}/results/fixed/cv_design_v3.json"))
nm = {"A22": "22 (baseline)", "B30_atrial": "30 (+ atrial)", "C34_all": "34 (+ atrial + template)"}
w("tab_cv", "\\begin{tabular}{llrrrrr}\n\\toprule\nFeatures & Class weights & Depth & Macro-$F_1$ & $F_1$ (S) & $F_1$ (V) & $F_1$ (F)\\\\\n\\midrule\n" +
  "".join(f"{nm[k.split('|')[0]]} & {k.split('|')[1].replace('balanced','inverse-frequency')} & {k.split('|')[2][1:]} & {v['macroF1']:.3f} & {100*v['S']['F1']:.1f} & {100*v['V']['F1']:.1f} & {100*v['F']['F1']:.1f}\\\\\n" for k, v in cv.items()) +
  "\\bottomrule\n\\end{tabular}\n")

w("tab_st", "\\begin{tabular}{lrrrr}\n\\toprule\nHigh-pass corner & median $|\\Delta\\mathrm{ST}|$ ($\\mu$V) & 95th pct. ($\\mu$V) & $>$50\\,$\\mu$V (\\%) & $>$100\\,$\\mu$V (\\%)\\\\\n\\midrule\n" +
  f"0.5 Hz & {S05['all']['st_absdiff_uV_p50']:.0f} & {S05['all']['st_absdiff_uV_p95']:.0f} & {100*S05['all']['frac_st_absdiff_gt_50uV']:.1f} & {100*S05['all']['frac_gt_100uV']:.1f}\\\\\n" +
  f"0.05 Hz & {S005['st_absdiff_uV_p50']:.0f} & {S005['st_absdiff_uV_p95']:.0f} & {100*S005['frac_gt_50uV']:.1f} & {100*S005['frac_gt_100uV']:.1f}\\\\\n" +
  "\\bottomrule\n\\end{tabular}\n")


# ---- before/after (DS2) ----
def ba(l, d): return f"{l} & " + " & ".join(f"{p(d['metrics'][c]['Se'])} & {p(d['metrics'][c]['PPV'])}" for c in CL) + f" & {d['macroF1']:.3f}\\\\\n"
dF = CC["S_F1_diff_after_minus_before"]
w("tab_before_after", "\\begin{tabular}{lrrrrrrrrr}\n\\toprule\n & \\multicolumn{2}{c}{N} & \\multicolumn{2}{c}{S} & \\multicolumn{2}{c}{V} & \\multicolumn{2}{c}{F} & \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\nFeatures & Se & $+P$ & Se & $+P$ & Se & $+P$ & Se & $+P$ & Macro-$F_1$\\\\\n\\midrule\n" +
  ba("22 (baseline)", CC["before_22"]) + ba("34 (selected on DS1)", CC["after_34"]) + "\\bottomrule\n\\end{tabular}\n")
open(f"{T}/num_before_after.txt", "w").write(f"dF1S={100*dF['point']:.1f} [{100*dF['CI95'][0]:.1f},{100*dF['CI95'][1]:.1f}]\n")

# ---- external validation ----
def exrow(l, d): return f"{l} & " + " & ".join(f"{p(d[c]['Se'])} & {p(d[c]['PPV'])}" for c in CL) + "\\\\\n"
body = ""
for db, lab in (("INCART", "INCART (lead II)"), ("SVDB", "SVDB (ECG1)")):
    body += f"\\multicolumn{{9}}{{l}}{{\\textit{{{lab}: {EX[db]['records']} records, {sum(EX[db]['class_counts'][c] for c in CL)} beats}}}}\\\\\n"
    body += exrow("Trained on DS1, reference fiducials", EX[db]["ann_DS1"])
    body += exrow("Trained on DS1+DS2, reference fiducials", EX[db]["ann_DS1+DS2"])
    body += exrow("Trained on DS1+DS2, 22 features", CC[f"{db}_ann_DS1+DS2_A22"]["metrics"])
    body += exrow("Trained on DS1+DS2, causal detector", EX[db]["e2e_DS1+DS2"])
    body += "\\addlinespace\n"
w("tab_external", "\\begin{tabular}{lrrrrrrrr}\n\\toprule\n & \\multicolumn{2}{c}{N} & \\multicolumn{2}{c}{S} & \\multicolumn{2}{c}{V} & \\multicolumn{2}{c}{F}\\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\nConfiguration & Se & $+P$ & Se & $+P$ & Se & $+P$ & Se & $+P$\\\\\n\\midrule\n" + body.rsplit("\\addlinespace\n", 1)[0] + "\\bottomrule\n\\end{tabular}\n")
dd = [(db, EX[db]["detection"]) for db in ("INCART", "SVDB")]
w("tab_ext_detection", "\\begin{tabular}{lrrrrr}\n\\toprule\nDatabase & Reference beats & Detections & TP & Se (\\%) & $+P$ (\\%)\\\\\n\\midrule\n" +
  "".join(f"{n} & {d['n_ref']} & {d['n_det']} & {d['tp']} & {100*d['Se']:.2f} & {100*d['PPV']:.2f}\\\\\n" for n, d in dd) + "\\bottomrule\n\\end{tabular}\n")
w("tab_ext_ci", "\\begin{tabular}{llcc}\n\\toprule\nDatabase & Class & Se, 95\\% CI (\\%) & $+P$, 95\\% CI (\\%)\\\\\n\\midrule\n" +
  "".join(f"{db} & {c} & {p(CC[f'{db}_ann_DS1+DS2_C34_all']['metrics'][c]['Se'])} [{p(CC[f'{db}_ann_DS1+DS2_C34_all']['CI95'][c]['Se'][0])}, {p(CC[f'{db}_ann_DS1+DS2_C34_all']['CI95'][c]['Se'][1])}] & {p(CC[f'{db}_ann_DS1+DS2_C34_all']['metrics'][c]['PPV'])} [{p(CC[f'{db}_ann_DS1+DS2_C34_all']['CI95'][c]['PPV'][0])}, {p(CC[f'{db}_ann_DS1+DS2_C34_all']['CI95'][c]['PPV'][1])}]\\\\\n"
          for db in ("INCART", "SVDB") for c in ("N", "S", "V")) + "\\bottomrule\n\\end{tabular}\n")

# ---- resources ----
import re
sz = open(f"{ROOT}/pipeline/mcu_build/size.txt").read()
els = re.findall(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+\d+\s+\w+\s+fw\.elf", sz, re.M)   # m0plus, m4f order
def agg(core, k, f): return f([v[core][k] for v in CS["records"].values()])
M = lambda core, k: agg(core, k, np.mean); X = lambda core, k: agg(core, k, np.max)
STATE = int(R['c_timing_x86_stderr'][0].split('state_bytes=')[1])
cy = {c: dict(ps=M(c, "push_mean"), p99=X(c, "push_p99"), mx=X(c, "push_max"), cb=M(c, "cls_mean"), cbx=X(c, "cls_max"), cps=X(c, "cycles_per_second"), hwm=X(c, "stack_hwm_bytes")) for c in ("m0plus", "m4f")}
f0, f4 = 48e6, 64e6
w("tab_resources", "\\begin{tabular}{lrr}\n\\toprule\nQuantity & Cortex-M0+ & Cortex-M4F\\\\\n\\midrule\n" +
  "\\multicolumn{3}{l}{\\textit{Compiled firmware (GCC 14.2, \\texttt{-O2})}}\\\\\n" +
  f"Flash: text + rodata + initialised data (bytes)$^a$ & {int(els[0][0]) + int(els[0][1])} & {int(els[1][0]) + int(els[1][1])}\\\\\n" +
  f"Static RAM: data + bss (bytes) & {int(els[0][1]) + int(els[0][2])} & {int(els[1][1]) + int(els[1][2])}\\\\\n" +
  f"Forest tables, read-only (bytes) & \\multicolumn{{2}}{{c}}{{{R['forest_export']['bytes_tables']}}}\\\\\n" +
  f"Pipeline state (bytes) & \\multicolumn{{2}}{{c}}{{{STATE}}}\\\\\n" +
  f"Worst-case stack, static analysis (bytes)$^b$ & {STK['m0plus']['app_worst_stack']} & {STK['m4f']['app_worst_stack']}\\\\\n" +
  f"Stack high-water mark in simulation (bytes) & {cy['m0plus']['hwm']:.0f} & {cy['m4f']['hwm']:.0f}\\\\\n" +
  "\\midrule\n\\multicolumn{3}{l}{\\textit{Simulated execution (cycle-approximate; not measured)$^c$}}\\\\\n" +
  f"Cycles per sample, conditioning + detection (mean) & {cy['m0plus']['ps']:.0f} & {cy['m4f']['ps']:.0f}\\\\\n" +
  f"Cycles per sample, 99th percentile & {cy['m0plus']['p99']:.0f} & {cy['m4f']['p99']:.0f}\\\\\n" +
  f"Cycles per sample, maximum (beat feature extraction) & {cy['m0plus']['mx']:.0f} & {cy['m4f']['mx']:.0f}\\\\\n" +
  f"Cycles per beat, forest (mean) & {cy['m0plus']['cb']:.0f} & {cy['m4f']['cb']:.0f}\\\\\n" +
  f"Total cycles per second of signal (worst record) & {cy['m0plus']['cps']/1e6:.2f}\\,M & {cy['m4f']['cps']/1e6:.3f}\\,M\\\\\n" +
  f"Processor load at 48\\,MHz (M0+) / 64\\,MHz (M4F) (\\%) & {100*cy['m0plus']['cps']/f0:.1f} & {100*cy['m4f']['cps']/f4:.2f}\\\\\n" +
  f"Worst-case time for one sample at the same clocks (ms) & {1000*cy['m0plus']['mx']/f0:.1f} & {1000*cy['m4f']['mx']/f4:.2f}\\\\\n" +
  "\\bottomrule\n\\end{tabular}\n")
json.dump(cy, open(f"{T}/num_cycles.json", "w"), indent=1, default=float)

# ---- energy ----
rows = ""
lab = {"stream_20B": "raw streaming, 20-byte notifications", "stream_DLE": "raw streaming, long packets", "edge": "on-device classification"}
for afe in ("MAX30003 (100 uA)", "ADS1291 (150 uA)"):
    for sc in ("stream_20B", "stream_DLE", "edge"):
        v = EN["scenarios"][f"{afe} | {sc}"]
        rows += f"{afe.split(' (')[0]} & {lab[sc]} & {v['I_uA']:.0f} ({v['I_lo_uA']:.0f}--{v['I_hi_uA']:.0f}) & {v['days_nominal']:.0f} ({v['days_range'][0]:.0f}--{v['days_range'][1]:.0f})\\\\\n"
w("tab_energy", "\\begin{tabular}{llrr}\n\\toprule\nFront end & Operating mode & $I_\\mathrm{avg}$ ($\\mu$A) & Lifetime (days)\\\\\n\\midrule\n" + rows + "\\bottomrule\n\\end{tabular}\n")
print("tables written:", sorted(os.listdir(T)))
