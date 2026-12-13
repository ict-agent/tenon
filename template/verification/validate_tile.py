"""Validate one dense TenonHL -> KAlgebra tile pair against an explicit model.

The MLIR parser/printer, the two templates below, and their correspondence to the
Lean definitions are trusted. Generic printing must agree for the *whole* modules.
This is intentionally narrower than accepting arbitrary kernels by matching names.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys

from tenon_artifacts import digest

HERE = Path(__file__).resolve().parent
LEAN = HERE / "lean-mlir"


@dataclass(frozen=True)
class Target:
    atom: str
    side: int
    cores: int
    banks: int
    spaces: tuple[str, str, str]
    swizzle: str


# Independent expected values for this rule. Compare TargetSpec.h and
# LowerToKAlgebraPass.cpp before extending the accepted subset.
TARGETS = {
    "m1": Target("m1_sgmm_f16_8x8x8", 8, 32, 32,
                 ("threadgroup", "threadgroup", "threadgroup"), "xor8"),
    "amd": Target("amd_cdna3_mfma_f16_16x16x16", 16, 304, 32,
                  ("lds", "lds", "lds"), "pad4"),
    "ascend_950dt": Target("ascend950dt_cube_f16_16x16x16", 16, 32, 16,
                           ("l1_fractal_zz", "l1_fractal_zn", "ub"), "none"),
}


def mode(target, width):
    if target.swizzle == "xor8" and width & (width - 1):
        return "pad8"
    return target.swizzle


def modules(platform, m, n, k):
    """Describe exactly one pure contraction. There are no loads or stores here."""
    t = TARGETS[platform]
    a, b, c = f"tensor<{m}x{k}xf16>", f"tensor<{k}x{n}xf16>", f"tensor<{m}x{n}xf32>"
    signature = f"func.func @dense(%a: {a}, %b: {b}, %c: {c}) -> {c}"
    types = f": ({a}, {b}, {c}) -> {c}"
    finish = f"return %d : {c}\n  }}\n}}\n"
    start = "module {\n  " + signature
    pre = start + f''' {{
    %d = tenon_hl.tile_matmul(%a, %b, %c) {{
      m = {m} : i64, n = {n} : i64, k = {k} : i64, dtype = "f16_f32",
      structure = "dense", diag_offset = 0 : i64
    }} {types}
    ''' + finish
    post = start + f''' attributes {{
      kalgebra.target = "{platform}", kalgebra.compute_units = {t.cores} : i64
    }} {{
'''
    for tag, rows, cols, space in [('A', m, k, t.spaces[0]), ('B', k, n, t.spaces[1])]:
        swizzle = mode(t, cols)
        bits = 3 if swizzle == 'xor8' else 0
        post += f'''    %layout{tag} = kalgebra.layout_map {{
      shape = array<i64: {rows}, {cols}>, stride = array<i64: {cols}, 1>,
      swizzle_bits = {bits} : i64, space = "{space}", tenon.operand = "{tag}"
    }} : index
    %swizzle{tag} = kalgebra.swizzle(%layout{tag}) {{
      mode = "{swizzle}", banks = {t.banks} : i64, ld_elems = {cols} : i64,
      elem_bytes = 2 : i64, tenon.operand = "{tag}"
    }} : (index) -> index
'''
    post += f'''    %d = kalgebra.mma_atom(%a, %b, %c) {{
      arch = "{platform}", atom_id = "{t.atom}", stage = 0 : i64,
      tile_m = {t.side} : i64, tile_n = {t.side} : i64, tile_k = {t.side} : i64,
      layout_a_swizzle = "{mode(t, k)}", layout_b_swizzle = "{mode(t, n)}",
      sram_space = "{t.spaces[2]}", tenon.tile_shape = array<i64: {m}, {n}, {k}>,
      tenon.structure = "dense", tenon.diag_offset = 0 : i64
    }} {types}
    ''' + finish
    return pre.encode(), post.encode()


def layout_check(rows, cols, swizzle):
    """Check capacity and injectivity of one zero-based logical operand chart.

    Model the index algebra in kalgebra/kalgebra/layout.py. Widen the same
    computation to 64 bits before multiplication to check 32-bit agreement.
    """
    try:
        import z3
    except ImportError:
        return {"status": "NOT_CHECKED", "reason": "z3-solver unavailable"}
    padding = {"none": 0, "pad4": 4, "pad8": 8, "xor8": 0}[swizzle]
    pitch = cols + padding
    capacity = rows * pitch * 2
    if capacity >= 2**32:
        return {"status": "ABSTAIN", "reason": "outside 32-bit tile model"}

    def slot(r, c):
        linear = r * pitch + c
        return linear ^ ((r & 7) * 8) if swizzle == "xor8" else linear

    r, c, other_r, other_c = z3.BitVecs("r c other_r other_c", 32)
    byte = slot(r, c) * 2
    wide = slot(z3.ZeroExt(32, r), z3.ZeroExt(32, c)) * 2
    queries = [
        ("capacity", z3.Or(z3.ZeroExt(32, byte) != wide, z3.UGE(wide + 1, capacity)), (r, c)),
        ("injectivity", z3.And(z3.ULT(other_r, rows), z3.ULT(other_c, cols),
                               z3.Or(r != other_r, c != other_c),
                               slot(r, c) == slot(other_r, other_c)), (r, c, other_r, other_c)),
    ]
    result = {"shape": [rows, cols], "mode": swizzle, "capacity_bytes": capacity,
              "index_bits": 32, "z3": z3.get_version_string()}
    for name, counterexample, variables in queries:
        solver = z3.SolverFor("QF_BV")
        solver.set(timeout=10000)
        solver.add(z3.ULT(r, rows), z3.ULT(c, cols), counterexample)
        outcome = solver.check()
        result[name] = str(outcome)
        if outcome == z3.sat:
            model = solver.model()
            return dict(result, status="FAIL", witness={
                str(v): model.eval(v, model_completion=True).as_long() for v in variables})
        if outcome != z3.unsat:
            return dict(result, status="ABSTAIN", reason=solver.reason_unknown())
    return dict(result, status="PASS")


def lean_check(upstream, shape):
    basis = {f.name: digest(f.read_bytes()) for f in [
        LEAN / "TenonTile.lean", LEAN / "check.sh", LEAN / "lean-mlir.rev", LEAN / "lean-toolchain"]}
    info = {"basis_sha256": basis, "theorem": "TenonTile.dense_rewrite",
            "instantiation": list(shape)}
    if not upstream:
        return dict(info, status="NOT_CHECKED", reason="no prepared Lean-MLIR checkout supplied")
    proc = subprocess.run(["bash", str(LEAN / "check.sh"), str(upstream.resolve()), *map(str, shape)],
                          capture_output=True, timeout=180)
    log = proc.stdout + proc.stderr
    status = {0: "PASS", 2: "ABSTAIN"}.get(proc.returncode, "ERROR")
    return dict(info, status=status, log_sha256=digest(log),
                diagnostics=log.decode(errors="replace")[-2000:])


def validate(args, report):
    target = TARGETS[args.target]
    m, n, k = args.shape
    if any(v <= 0 or v % target.side or v >= 2**31 for v in args.shape):
        return "ABSTAIN", "only positive, complete hardware tiles are modeled"
    pre_model, post_model = modules(args.target, m, n, k)
    pre = args.before.read_bytes() if args.before else pre_model
    (args.out / "before.mlir").write_bytes(pre)
    report["input_sha256"] = digest(pre)
    opt = args.opt.resolve()
    report["optimizer_sha256"] = digest(opt.read_bytes())

    def mlir(text, *options):
        p = subprocess.run([str(opt), *options], input=text, capture_output=True, timeout=30)
        if p.returncode or not p.stdout.strip():
            raise ValueError(p.stderr.decode(errors="replace")[-1500:] or "empty optimizer result")
        return p.stdout

    def same_module(left, right):
        return mlir(left, "--mlir-print-op-generic") == mlir(right, "--mlir-print-op-generic")

    if not same_module(pre, pre_model):
        return "ABSTAIN", "input outside the dense @dense template"
    post = args.after.read_bytes() if args.after else mlir(
        pre, "--tenon-lower-to-kalgebra=target=" + args.target)
    (args.out / "after.mlir").write_bytes(post)
    report["output_sha256"] = digest(post)
    report["output_origin"] = "provided" if args.after else "tenon-opt"
    if not same_module(post, post_model):
        return "ABSTAIN", "output differs from the modeled single rewrite"
    report["pair_matches_model"] = True
    report["layouts"] = {"A": layout_check(m, k, mode(target, k)),
                         "B": layout_check(k, n, mode(target, n))}
    report["lean"] = lean_check(args.lean_mlir, args.shape)
    states = {x["status"] for x in [*report["layouts"].values(), report["lean"]]}
    for status in ("FAIL", "ERROR", "ABSTAIN", "NOT_CHECKED"):
        if status in states:
            return status, "see individual obligations"
    if states != {"PASS"}:
        return "ERROR", "unexpected checker status"
    return "PASS", "modeled contraction and both logical operand layouts only"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("target", choices=TARGETS)
    cli.add_argument("--shape", nargs=3, type=int, metavar=("M", "N", "K"), default=[64, 64, 16])
    cli.add_argument("--opt", type=Path, default=HERE.parents[1] / "build" / "tenon-opt")
    cli.add_argument("--lean-mlir", type=Path, help="Prepared upstream checkout")
    cli.add_argument("--before", type=Path, help="Optional complete module matching the input template")
    cli.add_argument("--after", type=Path, help="Optional complete module instead of running the pass")
    cli.add_argument("--out", type=Path, required=True, help="New directory for the pair and report")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = {"schema": "tenon.dense.v1", "target": args.target, "shape_mnk": args.shape,
              "scope": "dense f16_f32, ordered shared update, static A/B layout charts",
              "driver_sha256": digest(Path(__file__).read_bytes()), "pair_matches_model": False,
              "device_code": "NOT_CHECKED"}
    try:
        status, reason = validate(args, report)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        status, reason = "ERROR", str(error)
    report.update(status=status, reason=reason)
    result = json.dumps(report, indent=2)
    (args.out / "report.json").write_text(result + "\n")
    print(result)
    return {"PASS": 0, "FAIL": 1, "ABSTAIN": 2, "NOT_CHECKED": 2, "ERROR": 3}[status]


if __name__ == "__main__":
    sys.exit(main())
