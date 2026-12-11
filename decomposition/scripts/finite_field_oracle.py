#!/usr/bin/env python3
"""Native prime-field S3 search using an optional cvc5 executable with CoCoA.

The leaf intervals are described by O(log width) field bits. Search never
enumerates factor-base points. Each query starts a fresh solver process;
internal and external timeouts stay unresolved, and every SAT witness is
independently lifted and checked against the full prescribed point.
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
import time

if __package__:
    from .s3_common import validate_domain, lift_s3, collect_s3_relations
else:
    from s3_common import validate_domain, lift_s3, collect_s3_relations


PROFILES = {
    "gb-poly": ("gb", "polynomial"),
    "split-poly": ("split", "polynomial"),
    "gb-branch": ("gb", "branch"),
}


def find_cvc5(explicit=None):
    candidates = [explicit, os.environ.get("CVC5_BIN"), shutil.which("cvc5"),
                  Path(__file__).resolve().parents[1]/"build/tools/cvc5-1.4.2/cvc5"]
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return str(Path(candidate).resolve())
        if candidate and (candidate == explicit or candidate == os.environ.get("CVC5_BIN")):
            raise FileNotFoundError(f"configured cvc5 executable is missing: {candidate}")
    raise FileNotFoundError("cvc5 with CoCoA is required; set CVC5_BIN to its executable")


def field_constant(value, p):
    return f"(as ff{value % p} F)"


def interval_formula(base, index, p, bit_mode):
    """Exact integer interval via field bits and a Boolean strict comparator.

The comparator ensures offset < width. As lower+width <= p, the accepted
integer sum cannot wrap modulo p. No O(width) disjunction or point list is
generated. The returned bit names are also used for independent model checks.
"""
    width = base.upper-base.lower
    bits = [f"b{index}_{j}" for j in range((width-1).bit_length())]
    f = lambda value: field_constant(value, p)
    lines = [f"(declare-const x{index} F)"]
    for bit in bits:
        lines.append(f"(declare-const {bit} F)")
        constraint = (f"(= (ff.mul {bit} {bit}) {bit})" if bit_mode == "polynomial" else
                      f"(or (= {bit} {f(0)}) (= {bit} {f(1)}))")
        lines.append(f"(assert {constraint})")
    terms = [f(base.lower)]+[f"(ff.mul {f(1 << j)} {bit})" for j, bit in enumerate(bits)]
    expression = terms[0] if not bits else "(ff.add "+" ".join(terms)+")"
    lines.append(f"(assert (= x{index} {expression}))")
    if bits and width != 1 << len(bits):
        less = "false"
        for j, bit in enumerate(bits):
            zero = f"(= {bit} {f(0)})"
            less = f"(or {zero} {less})" if width >> j & 1 else f"(and {zero} {less})"
        lines.append(f"(assert {less})")
    return lines, bits


def parse_model(output, p):
    pattern = r"\(define-fun (x[0-3]|t[01]|b\d+_\d+) \(\) \(_ FiniteField (\d+)\) #f(-?\d+)m(\d+)\)"
    values = {}
    for name, sort_order, value, value_order in re.findall(pattern, output):
        if int(sort_order) != p or int(value_order) != p or name in values:
            raise ValueError("malformed finite-field model")
        values[name] = int(value) % p
    if any(name not in values for name in ("x0", "x1", "x2", "x3", "t0", "t1")):
        raise ValueError("finite-field SAT result has no complete S3 model")
    return values


class FiniteFieldOracle:
    def __init__(self, curve, bases, profile="gb-branch", timeout_ms=1500, seed=73,
                 binary=None, wall_grace_ms=500):
        start = time.perf_counter()
        validate_domain(curve, bases)
        if profile not in PROFILES or timeout_ms < 1 or wall_grace_ms < 0:
            raise ValueError("invalid profile or timeout")
        self.curve, self.bases = curve, tuple(bases)
        self.profile, self.timeout_ms, self.seed = profile, timeout_ms, seed
        self.wall_timeout_seconds = (timeout_ms+wall_grace_ms)/1000
        self.binary = find_cvc5(binary)
        version = subprocess.run([self.binary, "--version"], text=True, capture_output=True,
                                 check=True, timeout=5).stdout.splitlines()[0]
        solver, bit_mode = PROFILES[profile]
        self.command = [self.binary, "--lang=smt2", "--dump-models", "--stats",
                        f"--ff-solver={solver}", f"--tlimit={timeout_ms}", f"--seed={seed % (1 << 31)}"]
        if bit_mode == "branch":
            self.command.append("--no-ff-elim-disjunctive-bit")
        f = lambda value: field_constant(value, curve.p)
        lines = ["(set-logic QF_FF)", "(set-option :produce-models true)",
                 f"(define-sort F () (_ FiniteField {curve.p}))",
                 f"""(define-fun s3 ((x F) (y F) (z F)) Bool
 (let ((xy (ff.mul x y)))
  (let ((pair (ff.add xy (ff.mul z (ff.add x y)) {f(-curve.a)})))
   (= (ff.mul pair pair)
      (ff.mul {f(4)} (ff.add x y z) (ff.add (ff.mul xy z) {f(curve.b)}))))))"""]
        self.bit_names = []
        for i, base in enumerate(bases):
            constraints, bits = interval_formula(base, i, curve.p, bit_mode)
            lines.extend(constraints)
            self.bit_names.append(bits)
        lines.extend(["(declare-const t0 F)", "(declare-const t1 F)",
                      "(assert (s3 x0 x1 t0))", "(assert (s3 x2 x3 t1))"])
        self.base_formula = "\n".join(lines)+"\n"
        self.metadata = dict(engine="cvc5", field_profile=profile, cvc5_version=version,
                             timeout_ms=timeout_ms, wall_timeout_seconds=self.wall_timeout_seconds,
                             leaf_bits=sum(map(len, self.bit_names)), s3_equations=3,
                             base_formula_bytes=len(self.base_formula.encode()),
                             build_seconds=time.perf_counter()-start)

    def formula(self, target):
        if target is None:
            raise ValueError("identity target must be handled by the relation collector")
        if not self.curve.contains(target):
            raise ValueError("target is off curve")
        return (self.base_formula+f"(assert (s3 t0 t1 {field_constant(target[0], self.curve.p)}))\n"
                +"(check-sat)\n")

    def decompose(self, target):
        start = time.perf_counter()
        source = self.formula(target)
        result = dict(status="unknown", reason="", points=None, fresh_process=True,
                      formula_bytes=len(source.encode()), field_conflicts=None)
        try:
            process = subprocess.run(self.command, input=source, text=True, capture_output=True,
                                     timeout=self.wall_timeout_seconds)
        except subprocess.TimeoutExpired:
            # subprocess.run kills and waits for this process before raising.
            result.update(reason="wall_timeout", seconds=time.perf_counter()-start)
            return result
        result.update(returncode=process.returncode, statistics=process.stderr)
        conflict = re.search(r"FF_LEMMA: (\d+)", process.stderr)
        if conflict:
            result["field_conflicts"] = int(conflict[1])
        lines = process.stdout.strip().splitlines()
        if process.returncode != 0:
            if "timeout" in process.stderr.lower():
                result["reason"] = "solver_timeout"
            else:
                raise RuntimeError(f"cvc5 failed ({process.returncode}): {process.stderr} {process.stdout}")
        elif not lines or lines[0] not in ("sat", "unsat", "unknown"):
            raise RuntimeError(f"cvc5 returned no recognized status: {process.stdout}")
        else:
            result["status"] = lines[0]
            if lines[0] == "sat":
                values = parse_model(process.stdout, self.curve.p)
                for i, (base, bits) in enumerate(zip(self.bases, self.bit_names)):
                    if any(values.get(bit) not in (0, 1) for bit in bits):
                        raise ValueError("model violates the bit domain")
                    offset = sum(values[bit] << j for j, bit in enumerate(bits))
                    if offset >= base.upper-base.lower or values[f"x{i}"] != base.lower+offset:
                        raise ValueError("model violates interval encoding")
                xs = tuple(values[f"x{i}"] for i in range(4))
                middle = tuple(values[f"t{i}"] for i in range(2))
                result.update(lift_s3(self.curve, self.bases, xs, middle, target),
                              abscissae=xs, middle=middle, field_model=values)
            elif lines[0] == "unknown":
                result["reason"] = "solver_unknown"
        result["seconds"] = time.perf_counter()-start
        return result


def solve_finite_field(curve, target, width=3, seed=73, profile="gb-branch", timeout_ms=1500,
                       max_attempts=100, max_unknowns=1, binary=None):
    factory = lambda curve, bases, budget, walk_seed: FiniteFieldOracle(
        curve, bases, profile, budget, walk_seed, binary)
    return collect_s3_relations(curve, target, factory, width, seed, timeout_ms,
                                max_attempts, max_unknowns)


def main():
    import argparse
    from dataclasses import asdict
    import json
    if __package__:
        from .relation_oracle import read_instance
    else:
        from relation_oracle import read_instance
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance", type=Path)
    parser.add_argument("--width", type=int, default=3)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--profile", choices=PROFILES, default="gb-branch")
    parser.add_argument("--query-ms", type=int, default=1500)
    parser.add_argument("--max-attempts", type=int, default=100)
    parser.add_argument("--max-unknowns", type=int, default=1)
    parser.add_argument("--cvc5")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    curve, target = read_instance(json.loads(args.instance.read_text()))
    report = solve_finite_field(curve, target, args.width, args.seed, args.profile, args.query_ms,
                                args.max_attempts, args.max_unknowns, args.cvc5)
    report.update(curve=asdict(curve), target=target)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    if report["status"] == "recovered":
        print(f"verified k={report['certificate']['scalar']}; source={report['recovery_source']}; "
              f"{report['s3_hits']} S3 hits; {report['seconds']:.3f}s")
        return 0
    print(f"incomplete: {report['reason']}; {report['unknown_queries']} unresolved queries; {report['seconds']:.3f}s")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
