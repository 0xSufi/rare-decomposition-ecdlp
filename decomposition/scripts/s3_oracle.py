#!/usr/bin/env python3
"""Target-anchored, x-only S3 search over disjoint interval bases.

For f(x)=x^3+a*x+b, disc_y(S3(x,y,z))=16*f(x)*f(z). On an odd
prime-order cofactor-one curve, a rational nonidentity root target anchors
rational lifts throughout an S3 tree. Sign-closed leaf bases let child signs
be flipped to align every edge. Disjoint leaf intervals prevent zero pair
sums, which a tree of affine S3 equations could otherwise miss.

This is a bounded experimental solver, not a claimed fast root algorithm.
UNKNOWN is not absence. The optional dependency is z3-solver==4.16.0.
"""

import time

import z3

if __package__:
    from .coordinate_oracle import FieldCircuit, formula_size
    from .s3_common import IntervalBase, random_intervals, validate_domain, symmetric_s3, lift_s3, collect_s3_relations
else:
    from coordinate_oracle import FieldCircuit, formula_size
    from s3_common import IntervalBase, random_intervals, validate_domain, symmetric_s3, lift_s3, collect_s3_relations


def s3_constraint(field, curve, x, y, z):
    """Symmetric formula using five modular products and no square roots."""
    xy = field.mul(x, y)
    pair = field.sub(field.add(xy, field.mul(z, field.add(x, y))), field.constant(curve.a))
    cubic = field.add(field.mul(xy, z), field.constant(curve.b))
    right = field.mul(field.add(field.add(x, y), z), cubic)
    twice = field.add(right, right)
    return field.mul(pair, pair) == field.add(twice, twice)


class S3Oracle:
    def __init__(self, curve, bases, encoding="fold", timeout_ms=1500, seed=73):
        start = time.perf_counter()
        validate_domain(curve, bases)
        if timeout_ms < 1:
            raise ValueError("timeout must be positive")
        self.curve, self.bases, self.timeout_ms = curve, tuple(bases), timeout_ms
        self.seed, self.generation = seed, 0
        self.solver = z3.SolverFor("QF_BV")
        self.solver.set(timeout=timeout_ms, random_seed=seed % (1 << 31))
        field = self.field = FieldCircuit(curve.p, self.solver, encoding)
        self.leaves = [field.variable(f"leaf_{i}") for i in range(4)]
        self.middle = [field.variable(f"middle_{i}") for i in range(2)]
        self.target_x = field.variable("target_x")
        for x, base in zip(self.leaves, bases):
            self.solver.add(z3.UGE(x, base.lower), z3.ULT(x, base.upper))
        self.solver.add(s3_constraint(field, curve, self.leaves[0], self.leaves[1], self.middle[0]),
                        s3_constraint(field, curve, self.leaves[2], self.leaves[3], self.middle[1]),
                        s3_constraint(field, curve, self.middle[0], self.middle[1], self.target_x))
        self.base_assertions = tuple(self.solver.assertions())
        self.ast_nodes = formula_size(self.base_assertions)
        self.field_products = field.products
        self.build_seconds = time.perf_counter()-start
        self.metadata = dict(engine="z3", ast_nodes=self.ast_nodes, field_products=self.field_products,
                             encoding=encoding, timeout_ms=timeout_ms, build_seconds=self.build_seconds,
                             z3_version=z3.get_version_string())

    def _lift(self, abscissae, middle, target):
        return lift_s3(self.curve, self.bases, abscissae, middle, target)

    def decompose(self, target):
        # O is outside this affine-tree interface. The relation collector can
        # use uG+vQ=O directly, so it never has to pose an identity-target query.
        if target is None:
            raise ValueError("identity target must be handled by the relation collector")
        if not self.curve.contains(target):
            raise ValueError("target is off curve")
        start = time.perf_counter()
        status, result = None, None
        self.solver.push()
        try:
            self.solver.add(self.target_x == target[0])
            status = self.solver.check()
            result = {"status": str(status), "reason": "", "points": None,
                      "solver_generation": self.generation, "reset_after_unknown": False}
            if status == z3.sat:
                model = self.solver.model()
                xs = tuple(model.eval(x, model_completion=True).as_long() for x in self.leaves)
                middle = tuple(model.eval(x, model_completion=True).as_long() for x in self.middle)
                result.update(self._lift(xs, middle, target), abscissae=xs, middle=middle)
            elif status == z3.unknown:
                result["reason"] = self.solver.reason_unknown()
            result["statistics"] = {k: v for k, v in self.solver.statistics()}
            return result
        finally:
            self.solver.pop()
            if status == z3.unknown:
                self.solver = z3.SolverFor("QF_BV")
                self.solver.set(timeout=self.timeout_ms, random_seed=self.seed % (1 << 31))
                self.solver.add(*self.base_assertions)
                self.field.solver = self.solver
                self.generation += 1
                result["reset_after_unknown"] = True
            if result is not None:
                result["seconds"] = time.perf_counter()-start


def solve_s3(curve, target, width=3, seed=73, encoding="fold", timeout_ms=1500,
             max_attempts=100, max_unknowns=1, max_seeds=128):
    factory = lambda curve, bases, budget, walk_seed: S3Oracle(curve, bases, encoding, budget, walk_seed)
    return collect_s3_relations(curve, target, factory, width, seed, timeout_ms,
                                max_attempts, max_unknowns, max_seeds)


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
    parser.add_argument("instance", type=Path)
    parser.add_argument("--width", type=int, default=3)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--encoding", choices=("fold", "quotient", "remainder"), default="fold")
    parser.add_argument("--query-ms", type=int, default=1500)
    parser.add_argument("--max-attempts", type=int, default=100)
    parser.add_argument("--max-unknowns", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    curve, target = read_instance(json.loads(args.instance.read_text()))
    report = solve_s3(curve, target, args.width, args.seed, args.encoding, args.query_ms,
                      args.max_attempts, args.max_unknowns)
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
