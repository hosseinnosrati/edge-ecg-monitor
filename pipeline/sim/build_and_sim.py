"""Cycle-approximate simulation of the compiled firmware (Cortex-M0+ and Cortex-M4F builds).
Functional execution: Unicorn (QEMU-based) Thumb/M-class emulation of the linked ELF.
Timing: per-instruction cycle costs from the Cortex-M0+ and Cortex-M4 Technical Reference Manuals,
applied to each executed instruction (Capstone decode; taken/not-taken branches resolved from the actual
next PC). Zero flash wait states and no bus contention are assumed. Results are ESTIMATES, not measurements."""
import os, sys, subprocess, json, numpy as np, wfdb
from elftools.elf.elffile import ELFFile
from unicorn import *
from unicorn.arm_const import *
from capstone import *
from capstone.arm import *
HERE = os.path.dirname(os.path.abspath(__file__)); C = os.path.join(HERE, "..", "c"); ROOT = os.path.join(HERE, "..", "..")

MIT = f"{ROOT}/data/mitdb/mit-bih-arrhythmia-database-1.0.0"
CORES = {"m0plus": "-mcpu=cortex-m0plus -mthumb -mfloat-abi=soft",
         "m4f": "-mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16"}
SECONDS = float(os.environ.get("SIM_SECONDS", 20))

def write_input(rec):
    r = wfdb.rdrecord(f"{MIT}/{rec}"); ch = 1 if rec == "114" else 0
    x = r.p_signal[: int(SECONDS * 360), ch].astype(np.float32)
    with open(f"{HERE}/sim_input.h", "w") as f:
        f.write(f"#define SIM_N {len(x)}\nstatic const float SIM_INPUT[SIM_N] = {{\n")
        f.write(",\n".join(", ".join(f"{v:.9e}f" for v in x[i:i + 8]) for i in range(0, len(x), 8)))
        f.write("};\n")
    return x

def build(core):
    elf = f"{HERE}/sim_{core}.elf"
    cmd = (f"arm-none-eabi-gcc {CORES[core]} -O2 -fno-math-errno -ffunction-sections -fdata-sections -I{C} "
           f"-nostartfiles -T {HERE}/sim.ld -Wl,--gc-sections -o {elf} {HERE}/sim_main.c {C}/ecg_pipeline.c -lm -lc -lgcc")
    subprocess.run(cmd, shell=True, check=True); return elf

# ---------------- cycle models ----------------
def regs_in_list(insn):
    return sum(1 for op in insn.operands if op.type == ARM_OP_REG)

def writes_pc(insn):
    if insn.mnemonic.startswith("pop") or insn.mnemonic.startswith("ldm"):
        return any(op.type == ARM_OP_REG and op.reg == ARM_REG_PC for op in insn.operands)
    if insn.mnemonic.startswith(("ldr",)) and insn.operands and insn.operands[0].type == ARM_OP_REG and insn.operands[0].reg == ARM_REG_PC:
        return True
    return False

def cost_m0p(insn, taken):
    m = insn.mnemonic.split(".")[0]
    if m in ("push", "stm", "stmia", "stmdb"): return 1 + regs_in_list(insn) - (1 if m.startswith("stm") else 0)
    if m in ("pop", "ldm", "ldmia"):
        n = regs_in_list(insn) - (1 if m.startswith("ldm") else 0); return (3 + n) if writes_pc(insn) else 1 + n
    if m.startswith("ldr") or m.startswith("str"): return 2
    if m == "bl": return 3
    if m in ("bx", "blx"): return 2
    if m == "b" or (m.startswith("b") and len(m) == 3 and m not in ("bic",)):   # b, beq, bne, ...
        return 2 if taken else 1
    if m in ("muls", "mul"): return 1      # single-cycle multiplier option (as implemented on nRF52 M4 / most M0+ parts)
    if m in ("dmb", "dsb", "isb"): return 3
    return 1

def cost_m4(insn, taken, P=2):
    m = insn.mnemonic.split(".")[0]
    if m in ("push", "stm", "stmia", "stmdb", "stmdb"): return 1 + regs_in_list(insn) - (1 if m.startswith("stm") else 0)
    if m in ("pop", "ldm", "ldmia"):
        n = regs_in_list(insn) - (1 if m.startswith("ldm") else 0); return 1 + n + (P if writes_pc(insn) else 0)
    if m in ("vpush", "vpop", "vldmia", "vstmia", "vldmdb", "vstmdb", "vldm", "vstm"):
        return 1 + regs_in_list(insn) - (0 if m in ("vpush", "vpop") else 1)
    if m in ("ldrd", "strd"): return 3
    if m in ("vldr", "vstr"): return 2
    if m.startswith("ldr") or m.startswith("str"): return 2
    if m in ("vdiv", "vsqrt"): return 14
    if m in ("vmla", "vmls", "vnmla", "vnmls", "vfma", "vfms", "vfnma", "vfnms"): return 3
    if m in ("sdiv", "udiv"): return 12   # 2..12 data-dependent; worst case used
    if m in ("mla", "mls", "smlal", "umlal"): return 2
    if m in ("bl", "blx", "bx"): return 1 + P
    if m in ("cbz", "cbnz"): return 1 + P if taken else 1
    if m == "b" or (m.startswith("b") and len(m) == 3 and m not in ("bic", "bfi", "bfc")):
        return 1 + P if taken else 1
    if m in ("dmb", "dsb", "isb"): return 4
    return 1   # data processing, MUL, VADD/VSUB/VMUL/VCMP/VMOV/VCVT/VMRS, IT

def simulate(core, elf):
    md = Cs(CS_ARCH_ARM, CS_MODE_THUMB | CS_MODE_MCLASS); md.detail = True
    uc = Uc(UC_ARCH_ARM, UC_MODE_THUMB | UC_MODE_MCLASS)
    uc.ctl_set_cpu_model(UC_CPU_ARM_CORTEX_M0 if core == "m0plus" else UC_CPU_ARM_CORTEX_M4)
    uc.mem_map(0x0, 1 << 20); uc.mem_map(0x20000000, 256 << 10)
    if core == "m4f":
        try: uc.mem_map(0xE000E000, 0x1000)
        except UcError: pass
    syms = {}
    with open(elf, "rb") as fh:
        e = ELFFile(fh)
        for seg in e.iter_segments():
            if seg["p_type"] == "PT_LOAD" and seg["p_filesz"]:
                uc.mem_write(seg["p_vaddr"], seg.data())
        for s in e.get_section_by_name(".symtab").iter_symbols(): syms[s.name] = s["st_value"]
        entry = e.header["e_entry"]
    mark = syms["MARK"]; cost = cost_m0p if core == "m0plus" else cost_m4
    cache = {}; st = dict(prev=None, cyc=0, region=None, start=0, push=[], cls=[], instr=0, fr=0, fstart=0, fpush=[], fcls=[])
    def hook_code(uc_, addr, size, _):
        p = st["prev"]
        if p is not None:
            insn, nxt = p; st["cyc"] += cost(insn, addr != nxt)
        ins = cache.get(addr)
        if ins is None:
            ins = next(md.disasm(bytes(uc_.mem_read(addr, size)), addr)); cache[addr] = ins
        st["prev"] = (ins, addr + size); st["instr"] += 1
    def hook_mem(uc_, access, addr, size, value, _):
        if addr != mark: return
        c = st["cyc"]
        if value in (1, 3): st["start"] = c; st["fstart"] = st["fr"]
        elif value == 2: st["push"].append(c - st["start"]); st["fpush"].append(st["fr"] - st["fstart"])
        elif value == 4: st["cls"].append(c - st["start"]); st["fcls"].append(st["fr"] - st["fstart"])
        elif value == 0xDEAD: uc_.emu_stop()
    def hook_fread(uc_, access, addr, size, value, _): st["fr"] += 1
    uc.hook_add(UC_HOOK_MEM_READ, hook_fread, begin=0, end=(1 << 20) - 1)
    uc.hook_add(UC_HOOK_CODE, hook_code); uc.hook_add(UC_HOOK_MEM_WRITE, hook_mem, begin=mark, end=mark + 3)
    if core == "m4f":
        try: uc.reg_write(UC_ARM_REG_C1_C0_2, uc.reg_read(UC_ARM_REG_C1_C0_2) | (0xF << 20))
        except Exception: pass
    top = 0x20000000 + (256 << 10) - 16; paint = 0x20000000 + (192 << 10)
    uc.mem_write(paint, b"\xa5" * (top - paint))          # stack painting for an empirical high-water mark
    uc.reg_write(UC_ARM_REG_SP, top)
    uc.emu_start(entry | 1, 0xFFFFFFFF)
    stk = bytes(uc.mem_read(paint, top - paint)); st["stack_hwm"] = top - paint - (len(stk) - len(stk.lstrip(b"\xa5")))
    nout = int.from_bytes(uc.mem_read(syms["nout"], 4), "little")
    cls = np.frombuffer(bytes(uc.mem_read(syms["out_cls"], nout)), np.int8)
    rr = np.frombuffer(bytes(uc.mem_read(syms["out_r"], 4 * nout)), np.int32)
    return np.array(st["push"]), np.array(st["cls"]), cls, rr, st["instr"], np.array(st["fpush"]), np.array(st["fcls"]), st["stack_hwm"]

if __name__ == "__main__":
    recs = sys.argv[1:] or ["100", "119", "232", "208"]
    out = {"seconds_per_record": SECONDS, "records": {}}
    for rec in recs:
        x = write_input(rec)
        # host reference run (same C code, x86-64) for functional cross-check
        x.tofile(f"{HERE}/in.f32")
        host = subprocess.run([f"{C}/ecg_host_cls", f"{HERE}/in.f32"], capture_output=True, text=True, check=True).stdout.split()
        href = np.array([[int(l.split(",")[0]), int(l.split(",")[-1])] for l in host])
        out["records"][rec] = {}
        for core in CORES:
            elf = build(core); push, cls_c, cls, rr, ni, fpush, fcls, hwm = simulate(core, elf)
            skip = 2 * 360   # exclude 2-s learning phase from per-sample statistics
            agree = float(np.mean((rr == href[:, 0]) & (cls == href[:, 1]))) if len(rr) == len(href) else None
            d = dict(n_samples=len(push), n_beats=len(cls_c), instructions=ni,
                     push_mean=float(push[skip:].mean()), push_p99=float(np.percentile(push[skip:], 99)), push_max=int(push.max()),
                     cls_mean=float(cls_c.mean()), cls_max=int(cls_c.max()),
                     cycles_per_second=float(push[skip:].mean() * 360 + cls_c.mean() * len(cls_c) / (len(push) / 360)),
                     host_match=agree, n_host=len(href),
                     flash_reads_per_sample=float(fpush[skip:].mean()), flash_reads_per_beat=float(fcls.mean()), stack_hwm_bytes=int(hwm))
            out["records"][rec][core] = d
            print(rec, core, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in d.items()}, flush=True)
    json.dump(out, open(os.environ.get("SIM_OUT", f"{ROOT}/results/fixed/cycle_sim.json"), "w"), indent=1)
