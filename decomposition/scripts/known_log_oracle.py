#!/usr/bin/env python3
"""Radix known-log bases: direct scalar relations, with all search costs charged.

F_i = {[d B^i]G : 0 <= d < B}. Canonical decompositions cover exactly
[0, min(B^m,r)) in the scalar, without a random-sumset assumption. Finding
one is exactly a bounded discrete logarithm; succinctness is not a speedup.

The bsgs engine is a standard time/memory baseline. The optional smt engine
uses a succinct scalar-multiplication circuit and no factor-base lookup table.
"""

from dataclasses import dataclass
from math import isqrt
import time

if __package__:
    from .relation_oracle import Arithmetic, verify_certificate
else:
    from relation_oracle import Arithmetic, verify_certificate


@dataclass(frozen=True)
class RadixBasis:
    order: int
    radix: int
    arity: int = 4

    def __post_init__(self):
        if self.order < 2 or not 2 <= self.radix <= self.order or self.arity < 1:
            raise ValueError("require r >= B >= 2 and positive arity")

    @property
    def limit(self):
        return min(self.radix**self.arity, self.order)

    def digits(self, scalar):
        if not 0 <= scalar < self.limit:
            raise ValueError("scalar is outside the canonical radix domain")
        digits = []
        for _ in range(self.arity):
            scalar, digit = divmod(scalar, self.radix)
            digits.append(digit)
        return tuple(digits)

    def decode(self, digits):
        if len(digits) != self.arity or any(not 0 <= d < self.radix for d in digits):
            raise ValueError("invalid radix digits")
        scalar = sum(d*self.radix**i for i, d in enumerate(digits))
        if scalar >= self.limit:
            raise ValueError("noncanonical or out-of-range radix witness")
        return scalar


class BoundedBSGS:
    """Exact interval membership and logarithm search, with reusable baby steps."""

    def __init__(self, arithmetic, limit, width=None):
        self.arithmetic, self.limit = arithmetic, limit
        if not 1 <= limit <= arithmetic.curve.order:
            raise ValueError("interval length must lie in [1,r]")
        self.width = min(limit, width if width is not None else isqrt(limit-1)+1)
        if self.width < 1:
            raise ValueError("baby-table width must be positive")
        self.baby = {}
        start = time.perf_counter()
        with arithmetic.phase("preprocessing"):
            point = None
            for j in range(self.width):
                arithmetic.tick("hash_probes")
                self.baby[point] = j
                point = arithmetic.add(point, arithmetic.curve.generator)
            self.stride = arithmetic.neg(point)
        self.build_seconds = time.perf_counter()-start

    def decompose(self, target):
        arithmetic = self.arithmetic
        if not arithmetic.curve.contains(target):
            raise ValueError("target is off curve")
        start = time.perf_counter()
        with arithmetic.phase("query"):
            arithmetic.tick("calls")
            current = target
            blocks = (self.limit+self.width-1)//self.width
            for block in range(blocks):
                arithmetic.tick("hash_probes")
                baby = self.baby.get(current)
                if baby is not None:
                    scalar = block*self.width+baby
                    # A match in the last rectangle can be outside the requested
                    # interval; returning it would be a false positive.
                    if scalar < self.limit:
                        with arithmetic.phase("witness"):
                            if arithmetic.mul(scalar, arithmetic.curve.generator) != target:
                                raise AssertionError("invalid bounded-BSGS witness")
                        return {"status": "sat", "scalar": scalar, "seconds": time.perf_counter()-start}
                if block+1 < blocks:
                    current = arithmetic.add(current, self.stride)
        return {"status": "unsat", "scalar": None, "seconds": time.perf_counter()-start}


class BoundedCoordinate:
    """Exact bounded-scalar circuit; finite budgets can return UNKNOWN.

    Only O(log L) public powers [2^j]G are precomputed. No list of the L
    interval points, B factor-base points, or unknown logarithms is embedded.
    Bounds c<L<=r exclude doubling/cancellation when a nonzero lower prefix
    is added to [2^j]G. This removes the general addition exceptional branches.
    """

    def __init__(self, arithmetic, limit, encoding="fold", timeout_ms=1500):
        import z3
        if __package__:
            from .coordinate_oracle import FieldCircuit, EncodedPoint, formula_size
        else:
            from coordinate_oracle import FieldCircuit, EncodedPoint, formula_size
        if not 1 <= limit <= arithmetic.curve.order or timeout_ms < 1:
            raise ValueError("require 1 <= L <= r and a positive timeout")
        start = time.perf_counter()
        self.z3, self.arithmetic, self.limit = z3, arithmetic, limit
        self.timeout_ms, self.generation = timeout_ms, 0
        self.solver = z3.SolverFor("QF_BV")
        self.solver.set(timeout=timeout_ms, random_seed=73)
        field = self.field = FieldCircuit(arithmetic.curve.p, self.solver, encoding)
        bits = max(1, (limit-1).bit_length())
        self.scalar = z3.BitVec("bounded_scalar", bits)
        if limit < 1 << bits:
            self.solver.add(z3.ULT(self.scalar, limit))
        with arithmetic.phase("preprocessing"):
            self.powers = [arithmetic.curve.generator]
            for _ in range(1, bits):
                self.powers.append(arithmetic.add(self.powers[-1], self.powers[-1]))
        first = z3.Extract(0, 0, self.scalar) == 1
        x = z3.If(first, field.constant(self.powers[0][0]), field.constant(0))
        y = z3.If(first, field.constant(self.powers[0][1]), field.constant(0))
        for j in range(1, bits):
            selected = z3.Extract(j, j, self.scalar) == 1
            nonzero_lower = z3.Extract(j-1, 0, self.scalar) != 0
            gx, gy = map(field.constant, self.powers[j])
            next_x, next_y = field.variable(f"x_{j}"), field.variable(f"y_{j}")
            slope = field.variable(f"slope_{j}")
            ordinary = z3.And(x != gx,
                              field.mul(slope, field.sub(gx, x)) == field.sub(gy, y),
                              next_x == field.sub(field.sub(field.mul(slope, slope), x), gx),
                              next_y == field.sub(field.mul(slope, field.sub(x, next_x)), y))
            self.solver.add(z3.If(z3.Not(selected), z3.And(next_x == x, next_y == y),
                                 z3.If(z3.Not(nonzero_lower), z3.And(next_x == gx, next_y == gy), ordinary)))
            x, y = next_x, next_y
        self.output = EncodedPoint(x, y, self.scalar == 0)
        self.base_assertions = tuple(self.solver.assertions())
        self.ast_nodes = formula_size(self.base_assertions)
        self.field_products = field.products
        self.build_seconds = time.perf_counter()-start

    def decompose(self, target):
        if not self.arithmetic.curve.contains(target):
            raise ValueError("target is off curve")
        z3, arithmetic = self.z3, self.arithmetic
        start = time.perf_counter()
        arithmetic.counts["query_calls"] += 1
        status, result = None, None
        self.solver.push()
        try:
            self.solver.add(self.field.pin(self.output, target))
            status = self.solver.check()
            result = {"status": str(status), "scalar": None, "reason": "",
                      "solver_generation": self.generation, "reset_after_unknown": False}
            if status == z3.sat:
                scalar = self.solver.model().eval(self.scalar, model_completion=True).as_long()
                with arithmetic.phase("witness"):
                    if not 0 <= scalar < self.limit or arithmetic.mul(scalar, arithmetic.curve.generator) != target:
                        raise AssertionError("invalid bounded-coordinate witness")
                result["scalar"] = scalar
            elif status == z3.unknown:
                result["reason"] = self.solver.reason_unknown()
            result["statistics"] = {key: value for key, value in self.solver.statistics()}
            return result
        finally:
            self.solver.pop()
            if status == z3.unknown:
                # Preserve the formula, not solver state after interrupted work.
                self.solver = z3.SolverFor("QF_BV")
                self.solver.set(timeout=self.timeout_ms, random_seed=73)
                self.solver.add(*self.base_assertions)
                self.field.solver = self.solver
                self.generation += 1
                result["reset_after_unknown"] = True
            if result is not None:
                result["seconds"] = time.perf_counter()-start


def certificate_for(curve, basis, bounded_scalar, offset):
    scalar = (bounded_scalar+offset) % curve.order
    U = -scalar % curve.order
    return {"columns": [], "U": U, "V": 1, "scalar": scalar,
            "terms": [{"weight": 1, "u": U, "v": 1, "row": []}],
            "known_log_witness": {"radix": basis.radix, "arity": basis.arity,
                                  "digits": basis.digits(bounded_scalar), "offset": offset}}


def verify_known_log_certificate(curve, target, certificate, arithmetic=None):
    arithmetic = arithmetic or Arithmetic(curve)
    witness = certificate["known_log_witness"]
    basis = RadixBasis(curve.order, witness["radix"], witness["arity"])
    bounded_scalar = basis.decode(witness["digits"])
    offset = witness["offset"]
    if not 0 <= offset < curve.order:
        raise ValueError("noncanonical target offset")
    if certificate["V"] != 1 or certificate["scalar"] != (bounded_scalar+offset) % curve.order:
        raise ValueError("known-log witness disagrees with the scalar relation")
    with arithmetic.phase("radix_verification"):
        subtotal = None
        for i, digit in enumerate(witness["digits"]):
            point = arithmetic.mul(digit*basis.radix**i % curve.order, curve.generator)
            subtotal = arithmetic.add(subtotal, point)
        shifted = arithmetic.add(target, arithmetic.neg(arithmetic.mul(offset, curve.generator)))
        if subtotal != shifted:
            raise ValueError("known-log decomposition does not match the shifted target")
    return verify_certificate(curve, target, certificate, arithmetic)


def solve_known_logs(curve, target, radix=3, arity=4, engine="bsgs", timeout_ms=1500,
                     max_windows=None, max_unknowns=1, width=None):
    start = time.perf_counter()
    if max_unknowns < 1 or (max_windows is not None and max_windows < 1):
        raise ValueError("query budgets must be positive")
    arithmetic = Arithmetic(curve)
    with arithmetic.phase("input_validation"):
        curve.validate(arithmetic)
        if not curve.contains(target) or arithmetic.mul(curve.order, target) is not None:
            raise ValueError("invalid public target")
    basis = RadixBasis(curve.order, radix, arity)
    if engine == "bsgs":
        oracle = BoundedBSGS(arithmetic, basis.limit, width)
    elif engine in ("smt-fold", "smt-quotient"):
        oracle = BoundedCoordinate(arithmetic, basis.limit, engine.removeprefix("smt-"), timeout_ms)
    else:
        raise ValueError("unknown bounded-log engine")
    report = {"status": "incomplete", "certificate": None, "reason": "window_limit", "engine": engine,
              "limit": basis.limit, "queries": [], "unknown_queries": 0,
              "build_seconds": oracle.build_seconds, "elimination_operations": 0}
    if isinstance(oracle, BoundedCoordinate):
        report.update(ast_nodes=oracle.ast_nodes, field_products=oracle.field_products,
                      public_power_records=len(oracle.powers))
    else:
        report.update(baby_records=len(oracle.baby), width=oracle.width)
    windows = (curve.order+basis.limit-1)//basis.limit
    if max_windows is not None:
        windows = min(windows, max_windows)
    with arithmetic.phase("targets"):
        stride = arithmetic.neg(arithmetic.mul(basis.limit, curve.generator)) if windows > 1 else None
    shifted = target
    for window in range(windows):
        result = oracle.decompose(shifted)
        result.update(window=window, offset=window*basis.limit, target=shifted)
        report["queries"].append(result)
        if result["status"] == "sat":
            certificate = certificate_for(curve, basis, result["scalar"], window*basis.limit)
            verify_known_log_certificate(curve, target, certificate, arithmetic)
            report.update(status="recovered", reason="", certificate=certificate)
            break
        if result["status"] == "unknown":
            report["unknown_queries"] += 1
            if report["unknown_queries"] >= max_unknowns:
                report["reason"] = "unknown_query_limit"
                break
        if window+1 < windows:
            with arithmetic.phase("targets"):
                shifted = arithmetic.add(shifted, stride)
    else:
        if not report["unknown_queries"] and windows == (curve.order+basis.limit-1)//basis.limit:
            raise AssertionError("exact window search failed to cover the whole subgroup")
    report.update(seconds=time.perf_counter()-start, group_additions=arithmetic.total_group_additions(),
                  counts=dict(arithmetic.counts))
    return report


def main():
    import argparse
    from dataclasses import asdict
    import json
    from pathlib import Path
    if __package__:
        from .relation_oracle import read_instance
    else:
        from relation_oracle import read_instance
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    solve_parser = commands.add_parser("solve", help="find a direct relation from public inputs")
    solve_parser.add_argument("instance", type=Path)
    solve_parser.add_argument("--radix", type=int, default=3)
    solve_parser.add_argument("--arity", type=int, default=4)
    solve_parser.add_argument("--engine", choices=("bsgs", "smt-fold", "smt-quotient"), default="bsgs")
    solve_parser.add_argument("--query-ms", type=int, default=1500)
    solve_parser.add_argument("--max-windows", type=int)
    solve_parser.add_argument("--output", type=Path, required=True)
    verify_parser = commands.add_parser("verify", help="check radix witnesses and the scalar relation")
    verify_parser.add_argument("certificate", type=Path)
    args = parser.parse_args()
    if args.command == "verify":
        data = json.loads(args.certificate.read_text())
        curve, target = read_instance(data)
        certificate = data["certificate"]
        if certificate is None:
            parser.error("this report contains no recovery certificate")
        certificate["columns"] = [None if p is None else tuple(p) for p in certificate["columns"]]
        verify_known_log_certificate(curve, target, certificate)
        print(f"verified k={certificate['scalar']}; U={certificate['U']}; V={certificate['V']}; radix witness valid")
        return 0
    curve, target = read_instance(json.loads(args.instance.read_text()))
    result = solve_known_logs(curve, target, args.radix, args.arity, args.engine, args.query_ms, args.max_windows)
    result.update(curve=asdict(curve), target=target)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    if result["status"] == "recovered":
        print(f"verified k={result['certificate']['scalar']}; {len(result['queries'])} queries; "
              f"V=1; {result['seconds']:.4f}s; {result['group_additions']} group calls")
        return 0
    print(f"incomplete: {result['reason']}; {result['seconds']:.4f}s")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
