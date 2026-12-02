# edge-ecg-monitor

A small, fully causal ECG arrhythmia classification pipeline written in C99 for microcontroller-class
devices, together with the Python code used to train it, evaluate it, and produce every table and figure
of the accompanying manuscript.

The pipeline takes a raw single-lead ECG stream (360 Hz) one sample at a time and does the following:

1. Conditioning with causal biquads: a 60 Hz notch (50 Hz for INCART) followed by a 0.5–40 Hz Butterworth band-pass.
2. QRS detection with a causal Pan–Tompkins detector.
3. Extraction of 34 beat features: 22 baseline morphology/interval features, 4 template-normalised features,
   6 atrial features (P-wave and PR interval) and 2 RR-context features.
4. Classification of each beat into the AAMI classes N, S, V or F with a 50-tree random forest (depth 4),
   exported as constant tables (750 internal nodes, 800 leaves, 10,050 bytes).

The C code uses no dynamic allocation. It builds for the host
(used by the evaluation scripts) and for Cortex-M0+ (soft float) and Cortex-M4F (hard float).

> **Note on the earlier version of this repository.** The previous README reported 100 % accuracy. That figure came
> from a random beat-level split of two records (100 and 119), so training and test beats came from the same
> patients. It is an intra-patient result, it does not measure generalisation, and it is **superseded** by the
> inter-patient results below. The old code is still available in the history of the `main` branch.

## Evaluation protocol

- **Data:** MIT-BIH Arrhythmia Database, 44 non-paced records (lead MLII). Beats are mapped to AAMI EC57
  classes N, S, V, F. Class Q is excluded. The first and last beat of each record, and beats without a full window, are skipped.
- **Inter-patient split (de Chazal et al.):** DS1 (22 records) for training and model selection, DS2 (22 other records) for testing.
  No patient appears in both sets.
- **Model selection** uses only DS1 (leave-two-records-out cross-validation, 11 folds). DS2 is evaluated once per reported configuration.
- **Detector matching** follows EC57 with a 150 ms window. "Reference fiducials" means the classifier is
  given the annotated R-peak positions; "end-to-end" means it uses peaks found by the causal detector, and missed beats are counted as errors.
- **Confidence intervals** are record-level bootstrap intervals (1000 replicates).
- **External validation:** INCART (lead II, 257 Hz, 50 Hz mains, 75 records) and the MIT-BIH Supraventricular
  Arrhythmia Database (ECG1, 128 Hz, 78 records), resampled to 360 Hz. Nothing is tuned on these data.

## Results (DS2, inter-patient)

| Configuration | Acc | N Se / +P | S Se / +P | V Se / +P | F Se / +P |
|---|---|---|---|---|---|
| Causal chain, reference fiducials | 93.1 | 96.6 / 96.4 | 24.6 / 26.7 | **93.2 / 89.4** | 24.7 / 32.5 |
| Zero-phase chain, reference fiducials | 93.1 | 96.3 / 96.6 | 27.1 / 28.0 | 94.3 / 86.9 | 27.3 / 37.5 |
| Causal chain, causal detector (end-to-end) | 92.5 | 96.0 / 96.4 | 22.8 / 25.4 | 93.8 / 85.6 | 26.5 / 30.9 |

Ventricular beats are detected well. Supraventricular (S) and fusion (F) beats are not: sensitivity is about
25 % for both S and F, which is typical for a small model under inter-patient evaluation.
The causal QRS detector reaches 99.62 % sensitivity and 99.86 % positive predictivity on DS2.

For comparison, the same 34-feature model evaluated with an intra-patient random beat split reaches 97.1 % accuracy at
depth 4 and 99.3 % with unbounded depth, which shows how much of the old headline number was patient leakage.
External results (INCART, SVDB), the 22- versus 34-feature comparison, per-class confidence intervals and the
cross-validation grid are in the generated tables (see below) and in `results/fixed/*.json`.

## Cycle counts and energy are estimates

No hardware was used for the numbers below.

- **Flash/RAM and stack** come from real builds with `arm-none-eabi-gcc` 14.2 (`-O2`) and static stack analysis.
  Cortex-M0+: about 21.5 kB flash, 4.2 kB RAM; Cortex-M4F: about 15.3 kB flash, 4.1 kB RAM.
- **Cycle counts are simulated.** The linked firmware is executed in Unicorn and each executed instruction is costed with the
  Arm Technical Reference Manual cycle tables (zero flash wait states, single-cycle multiplier assumed on the M0+).
  They are cycle-approximate, not measurements. Reported load: about 9 % of a 48 MHz Cortex-M0+ and 0.3 % of a 64 MHz Cortex-M4F at 360 Hz.
- **Energy and battery life are datasheet-based estimates** (nRF52832, MAX30003 / ADS1291, CR2032 at 225 mAh with 80 % usable
  capacity), with a sensitivity range. They should be confirmed with measurements on real hardware.

## Repository layout

```
pipeline/
  c/               C library (ecg_pipeline.c/.h), filter coefficients, exported forest, host and MCU entry points
  sim/             cycle-approximate simulation of the Cortex-M builds
  mcu_build/       size and static stack analysis scripts for Cortex-M0+ / M4F
  energy/          datasheet-based energy model
  *.py             training, evaluation, cross-validation, external validation, tables and figures
scripts/           shared loader/metrics code, data download, and the original-feature comparison
results/           JSON outputs of the scripts (these are what the tables are built from)
legacy/            the original src/ package and model, kept only so the comparison with the old features can be rerun
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py        # MIT-BIH, INCART and SVDB from PhysioNet into ./data
./pipeline/build_host.sh               # host binaries used by the evaluation scripts (needs gcc)
```

The simulation additionally needs `arm-none-eabi-gcc` on the PATH. The downloads are large (INCART alone is several hundred MB).

## Reproducing the paper

Run the steps in this order from the repository root. Each script writes a JSON file to `results/` (or `results/fixed/`).

```bash
python pipeline/cv_design_v3.py          # DS1 leave-records-out cross-validation       -> results/fixed/cv_design_v3.json
python pipeline/evaluate_v3.py           # DS1 -> DS2 evaluation, forest export          -> results/fixed/evaluation_v3.json
python pipeline/compare_and_ci.py        # 22 vs 34 features, bootstrap CIs              -> results/fixed/compare_and_ci.json
python pipeline/external_validation.py   # INCART and SVDB                               -> results/fixed/external_validation.json
python pipeline/st_distortion.py         # ST distortion, 0.5 Hz high-pass               -> results/fixed/st_distortion.json
python pipeline/st_distortion_005.py     # ST distortion, 0.05 Hz high-pass              -> results/fixed/st_distortion_005Hz.json
(cd pipeline/mcu_build && ./build.sh > size.txt && python stack.py)   # flash/RAM and worst-case stack
python pipeline/sim/build_and_sim.py     # cycle-approximate simulation                  -> results/fixed/cycle_sim.json
python pipeline/energy/energy_model_v2.py                                    # -> results/fixed/energy_model_v2.json
python pipeline/make_tables.py           # LaTeX tables                                  -> paper/tables/
python pipeline/make_figures.py          # figures 2-4                                   -> paper/figures/
python pipeline/make_figures_results.py  # figures 5-7                                   -> paper/figures/
```

The committed JSON files in `results/` are the outputs of exactly these scripts, so `make_tables.py` and the figure scripts
can be run directly without redoing the training (figures 5–7 need the model written by `evaluate_v3.py`).

Where each table of the manuscript comes from:

| Table (file in `paper/tables/`) | Content | Source |
|---|---|---|
| `tab_dataset` | Beats per class | `evaluate_v3.py` |
| `tab_detection`, `tab_ext_detection` | QRS detection, MIT-BIH and external | `evaluate_v3.py`, `external_validation.py` |
| `tab_main` | DS2 classification, three configurations | `evaluate_v3.py` |
| `tab_ci` | Bootstrap CIs on DS2 | `evaluate_v3.py` |
| `tab_before_after` | 22 vs 34 features | `compare_and_ci.py` |
| `tab_external`, `tab_ext_ci` | INCART / SVDB results and CIs | `external_validation.py`, `compare_and_ci.py` |
| `tab_binary`, `tab_original_features` | Earlier 8-feature evaluation, binary N vs V, filter variants | `scripts/01_reproduce_original.py`, `scripts/02_evaluate.py` |
| `tab_leakage` | Intra- vs inter-patient protocol | `evaluate_v3.py` |
| `tab_st` | ST-level distortion of causal filtering | `st_distortion.py`, `st_distortion_005.py` |
| `tab_resources` | Flash, RAM, stack, simulated cycles | `mcu_build/`, `sim/build_and_sim.py` |
| `tab_energy` | Energy and battery-life estimate | `energy/energy_model_v2.py` |
| `tab_cv` | Cross-validation grid on DS1 | `cv_design_v3.py` |

`scripts/01_reproduce_original.py` and `scripts/02_evaluate.py` rerun the original eight-feature model and its variants
using the code in `legacy/`; they are only needed for the comparison tables.

## Limitations

- S and F sensitivity is low under inter-patient evaluation. The model is a small forest meant to fit in a few kilobytes.
- Results are for single-lead data (MLII, lead II or ECG1) at 360 Hz after resampling; other leads or sensors were not tested.
- Cycle counts and energy are simulated and estimated, not measured.
- This is research code and is not a medical device.

## License

MIT, see `LICENSE`.
