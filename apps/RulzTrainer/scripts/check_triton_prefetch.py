"""Compile the int8 backward kernel (quant._i8_grad_mm_kernel) ahead of time for RTX 30 / 40 GPUs, with and without
triton's prefetch pass, and compare what ptxas makes of each: registers, spills, stack. Needs no GPU (triton compiles
for a named architecture and ships ptxas); runs nothing on one. Changes nothing in the trainer.

    python scripts/check_triton_prefetch.py [--arch 86,89] [--out-dtype bf16] [--keep-ir DIR]

Since triton 3.8 the prefetch pass, which triton runs on sm_8x only, carries the 8-bit operands of the GEMM loop's next
iteration one byte per register; the trainer compiles this kernel without it
(quant.install_prefetch_skip). Per architecture and autotune config this prints, with the pass / without it:
  - registers per thread, spill stores + loads (bytes), stack frame (bytes), from `ptxas -v` with triton's own flags;
  - the loop-carried values in the dot-operand layout (what the prefetch pass adds: the next iteration's A and B
    sub-tiles, held in registers across the loop) and the shared-memory loads in the TTGIR.
Spills are what makes the kernel slow; fewer registers can also mean more programs per SM. It says nothing about
time: scripts/bench_i8_grad.py --prefetch-ab measures that on a GPU.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DTYPES = {"bf16": "*bf16", "fp16": "*fp16", "fp32": "*fp32"}


def ptxas_report(ptx: str, arch: int) -> dict:
    """`ptxas -v` on `ptx` with the flags triton's make_cubin passes: registers, spill bytes, stack frame."""
    from triton.backends.nvidia.compiler import get_ptxas

    try:
        from triton.backends.nvidia.compiler import sm_arch_from_capability
        gpu = sm_arch_from_capability(arch)  # "sm_120a" for an RTX 50: what triton's own ptxas call names
    except ImportError:
        gpu = f"sm_{arch}"
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "k.ptx"
        src.write_text(ptx)
        cmd = [get_ptxas(arch).path, "-lineinfo", "-v", "--regAllocOptLevel=2", f"--gpu-name={gpu}", str(src),
               "-o", str(Path(d) / "k.o")]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    log = res.stderr + res.stdout
    num = lambda pat: int(m.group(1)) if (m := re.search(pat, log)) else -1  # noqa: E731
    return {"regs": num(r"Used (\d+) registers"), "spill_st": num(r"(\d+) bytes spill stores"),
            "spill_ld": num(r"(\d+) bytes spill loads"), "stack": num(r"(\d+) bytes stack frame")}


def ttgir_report(ttgir: str) -> dict:
    """Loop-carried dot-operand values of the main scf.for (the prefetch pass's register-held next sub-tiles) and the
    shared-memory loads, counted in the TTGIR text."""
    carried = 0
    for line in ttgir.splitlines():
        if "scf.for" in line and "iter_args" in line and "->" in line:
            carried += line.split("->", 1)[1].count("dot_op")
    return {"carried_dot_operands": carried, "local_loads": ttgir.count("ttg.local_load")}


def compile_one(Q, arch: int, cfg, out_type: str, skip: bool):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    fn = Q._i8_grad_mm_kernel.fn
    if skip:
        state = Q.install_prefetch_skip(force=True)
        if state != "installed":
            raise RuntimeError(f"cannot leave the pass out on this triton: {state}")
    else:
        Q.remove_prefetch_skip()
    types = {"g_ptr": "*i8", "q_ptr": "*i8", "gs_ptr": "*fp32", "o_ptr": out_type}
    # sqk = 1: the weight as stored, n-major (triton specializes a 1 into a constant, so a real launch compiles this)
    constexprs = dict(cfg.kwargs, NO_PREFETCH=skip, sqk=1)
    # fused_lora's epilogue arguments are None without a LoRA, which triton compiles as constants (no epilogue)
    constexprs.update({name: None for name in ("xd_ptr", "dn_ptr", "R", "sxd", "sdn", "BLOCK_R", "R_TILES")
                       if name in fn.arg_names})
    signature = {}
    for name in fn.arg_names:
        signature[name] = "constexpr" if name in constexprs else types.get(name, "i32")
    # what a launch with 16-byte aligned tensors and 16-divisible N, K and strides specializes on (Krea 2's shapes)
    aligned = {"g_ptr", "q_ptr", "gs_ptr", "o_ptr", "N", "K", "M_KEY", "sgm", "sqn", "som"}
    attrs = {(i,): [["tt.divisibility", 16]] for i, name in enumerate(fn.arg_names) if name in aligned}
    src = ASTSource(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
    k = triton.compile(src, target=GPUTarget("cuda", arch, 32),
                       options={"num_warps": cfg.num_warps, "num_stages": cfg.num_stages})
    return dict(ptxas_report(k.asm["ptx"], arch), **ttgir_report(k.asm["ttgir"])), k.asm


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", default="86,89", help="compute capabilities, e.g. 80,86,89 (120 for an RTX 50)")
    ap.add_argument("--out-dtype", default="bf16", choices=sorted(DTYPES))
    ap.add_argument("--keep-ir", default="", help="write each compile's TTGIR and PTX into this folder")
    args = ap.parse_args()
    # a fresh triton cache: every config compiles here, nothing is read from (or left in) the user's cache
    tmp_cache = tempfile.TemporaryDirectory()
    os.environ["TRITON_CACHE_DIR"] = tmp_cache.name
    sys.path.insert(0, str(ROOT))
    try:
        import triton
        import rulztrainer.quant as Q
    except ImportError as e:
        print(f"needs triton ({e})")
        return 2
    if not Q.HAS_TRITON:
        print("triton did not import for rulztrainer.quant (or RULZ_W8A8_TRITON=0)")
        return 2
    print(f"triton {triton.__version__}; the trainer's own state at import: {Q.PREFETCH_SKIP_STATE}")
    keep = Path(args.keep_ir) if args.keep_ir else None
    if keep:
        keep.mkdir(parents=True, exist_ok=True)
    worst = 0
    for arch in [int(a) for a in args.arch.split(",") if a.strip()]:
        print(f"\nsm_{arch}  config | with the pass: regs, spill st/ld B, stack B, carried dot operands, local loads"
              f" | without it: the same")
        for cfg in Q._int8_grad_configs():
            name = (f"BM{cfg.kwargs['BM']} BK{cfg.kwargs['BK']} BN{cfg.kwargs['BN']} "
                    f"w{cfg.num_warps} s{cfg.num_stages}")
            rows = []
            for skip in (False, True):
                try:
                    rep, asm = compile_one(Q, arch, cfg, DTYPES[args.out_dtype], skip)
                except Exception as e:  # noqa: BLE001  (a config this arch cannot hold: shared memory, ...)
                    rows.append(f"failed: {type(e).__name__}: {str(e).splitlines()[0][:80]}")
                    continue
                if keep:
                    tag = f"sm{arch}_{name.replace(' ', '_')}_{'noprefetch' if skip else 'prefetch'}"
                    (keep / f"{tag}.ttgir").write_text(asm["ttgir"])
                    (keep / f"{tag}.ptx").write_text(asm["ptx"])
                spills = rep["spill_st"] + rep["spill_ld"]
                if not skip:
                    worst = max(worst, spills)
                rows.append(f"{rep['regs']:3d} regs, spill {rep['spill_st']:5d}/{rep['spill_ld']:5d}, "
                            f"stack {rep['stack']:5d}, carried {rep['carried_dot_operands']}, "
                            f"local_load {rep['local_loads']}")
            print(f"  {name:28s} | {rows[0]} | {rows[1] if len(rows) > 1 else ''}")
    Q.install_prefetch_skip()  # back to what the trainer does at import
    tmp_cache.cleanup()
    print("\nWith the pass, the most spilled bytes in one config:", worst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
