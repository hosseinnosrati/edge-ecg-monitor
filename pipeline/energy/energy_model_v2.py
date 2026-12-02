"""Datasheet-based ESTIMATE of average current and CR2032 lifetime (no hardware measurement).
Sources: nRF52832 Product Specification v1.9 (CPU 3.7 mA at 64 MHz from flash, cache on, DC/DC, 3 V; radio total current
TX 0 dBm 7.1 mA, RX 1 Mbit/s 6.5 mA incl. HFCLK; System ON + RTC wake 1.9 uA); MAX30003 data sheet Rev 3 (ECG channel
IAVDD+IDVDD 100 uA typ at 1.8 V); ADS1291 data sheet SBAS502C (450 uW normal mode at 3 V analog supply = 150 uA at 3 V);
Panasonic CR2032 datasheet (225 mAh nominal at 0.2 mA continuous drain). Processing load from the cycle-approximate
simulation of the Cortex-M4F build (results/fixed/cycle_sim.json). Quantities that are not data-sheet values are ASSUMPTIONS
and are varied in the sensitivity range."""
import json, os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sim = json.load(open(f"{ROOT}/results/fixed/cycle_sim.json"))
CYC = max(v["m4f"]["cycles_per_second"] for v in sim["records"].values())     # worst simulated record, cycles per second of signal
I_CPU, F_CPU = 3.7e-3, 64e6
I_TX, I_RX, I_SLEEP, T_RAMP = 7.1e-3, 6.5e-3, 1.9e-6, 140e-6
AFE = {"MAX30003 (100 uA)": 100e-6, "ADS1291 (150 uA)": 150e-6}
CAP = 225.0; FS, BYTES = 360, 2
def ble_current(ci, n_pkt_per_s, payload, ovh):
    ev = 1.0 / ci; widen = 100e-6 * ci + 32e-6
    q_event = ovh * I_CPU + T_RAMP * I_RX + widen * I_RX
    pkt_per_ev = max(1.0, n_pkt_per_s / ev)
    q_pkt = (80e-6 + 2 * 150e-6) * I_RX + (10 + payload) * 8e-6 * I_TX
    return ev * (q_event + pkt_per_ev * q_pkt)
def scenario(name, afe_i, ovh, wake):
    fifo = FS / 32.0 * wake * I_CPU
    if name == "stream_20B":       radio = ble_current(0.030, FS * BYTES / 20.0, 27, ovh); cpu = 0.0
    elif name == "stream_DLE":     radio = ble_current(0.250, 4.0, 187, ovh); cpu = 0.0
    else:                          radio = ble_current(1.0, 1.0, 15, ovh); cpu = CYC / F_CPU * I_CPU
    return afe_i + I_SLEEP + fifo + radio + cpu, dict(afe=afe_i, sleep=I_SLEEP, fifo=fifo, radio=radio, cpu=cpu)
out = {"cycles_per_second_m4f_worst": CYC, "cpu_duty": CYC / F_CPU, "scenarios": {}}
days = lambda i, d: CAP * d / (i * 1e3) / 24
for afe, i_afe in AFE.items():
    for sc in ("stream_20B", "stream_DLE", "edge"):
        nom, parts = scenario(sc, i_afe, 0.5e-3, 50e-6)
        lo, _ = scenario(sc, i_afe, 0.25e-3, 25e-6); hi, _ = scenario(sc, i_afe, 1.0e-3, 100e-6)
        v = dict(I_uA=nom * 1e6, I_lo_uA=lo * 1e6, I_hi_uA=hi * 1e6, parts_uA={k: x * 1e6 for k, x in parts.items()},
                 days_nominal=days(nom, 0.8), days_range=[days(hi, 0.6), days(lo, 0.9)])
        out["scenarios"][f"{afe} | {sc}"] = v
        print(f"{afe:20s} {sc:11s} I={v['I_uA']:6.1f} uA [{v['I_lo_uA']:.1f}-{v['I_hi_uA']:.1f}] life {v['days_nominal']:.1f} d "
              f"[{v['days_range'][0]:.1f}-{v['days_range'][1]:.1f}] " + ", ".join(f"{k}={x:.1f}" for k, x in v["parts_uA"].items()))
json.dump(out, open(f"{ROOT}/results/fixed/energy_model_v2.json", "w"), indent=1)
