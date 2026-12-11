#!/usr/bin/env python3
"""Reuse a target-independent Boolean S3 formula to find one informative witness.

Setup and online search are reported separately and charged by the one-shot
wrapper. MiniSat's interruption is cooperative; the timer is not a process kill.
There is no proved below-square-root bound for this experimental search.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from threading import Event, Timer
import time

import pysat
from pysat.solvers import Minisat22
import z3

if __package__:
    from .counted_power_oracle import compile_cnf
    from .relation_oracle import Arithmetic, read_instance, verify_certificate
    from .s3_common import validate_curve_domain
    from .signed_power_oracle import lift_tree, signed_certificate
else:
    from counted_power_oracle import compile_cnf
    from relation_oracle import Arithmetic, read_instance, verify_certificate
    from s3_common import validate_curve_domain
    from signed_power_oracle import lift_tree, signed_certificate


class IncrementalSATOracle:
    """One curve-specific formula and learned clause database; sequential queries."""

    def __init__(self, curve, shape='balanced', encoding='auto'):
        start = time.perf_counter()
        if not 3 < curve.p < 2**31 or curve.order < 5:
            raise ValueError('need 3 < p < 2**31 and order at least five')
        if shape not in ('balanced','chain') or encoding not in ('auto','fold','remainder'):
            raise ValueError('unsupported SAT-tree shape or arithmetic encoding')
        self.curve = curve
        arithmetic = Arithmetic(curve)
        with arithmetic.phase('input_validation'):
            validate_curve_domain(curve, arithmetic)
        self.cnf, self.bits, self.tree, self.powers, metadata = compile_cnf(
            curve, None, shape, encoding, arithmetic, symbolic_target=True)
        source = self.cnf.source().encode()
        self.metadata = dict(metadata, engine='MiniSat 2.2', pysat_version=pysat.__version__,
                             z3_version=z3.get_version_string(), shape=shape,
                             symbolic_target=True, input_mapping=self.bits, points=self.powers,
                             input_bits=sum(map(len,self.bits.values())),
                             cnf_variables=self.cnf.variables, cnf_clauses=len(self.cnf.clauses),
                             cnf_bytes=len(source), cnf_sha256=hashlib.sha256(source).hexdigest(),
                             setup_counts=dict(arithmetic.counts),
                             setup_group_additions=arithmetic.total_group_additions())
        self.solver = Minisat22(bootstrap_with=self.cnf.clauses)
        self.metadata['setup_seconds'] = time.perf_counter()-start
        self.queries = 0
        self.search_generation = 0

    def reset_search(self):
        """Discard native learned state, retaining the curve-specific input CNF."""
        if self.solver is None:
            raise RuntimeError('SAT oracle is closed')
        start = time.perf_counter()
        self.solver.delete()
        self.solver = Minisat22(bootstrap_with=self.cnf.clauses)
        self.search_generation += 1
        return time.perf_counter()-start

    def close(self):
        if self.solver is not None:
            self.solver.delete()
            self.solver = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def query(self, target, timeout_ms=2000, conflict_budget=None):
        start = time.perf_counter()
        if self.solver is None:
            raise RuntimeError('SAT oracle is closed')
        if timeout_ms < 1 or (conflict_budget is not None and conflict_budget < 1):
            raise ValueError('positive query time and conflict budgets required')
        arithmetic = Arithmetic(self.curve)
        with arithmetic.phase('target_validation'):
            if not self.curve.contains(target) or arithmetic.mul(self.curve.order,target) is not None:
                raise ValueError('invalid public target')
        self.queries += 1
        report = dict(status='incomplete', reason='', certificate=None, information_rank_gain=0,
                      recovery_source=None, query_index=self.queries, query_ms_budget=timeout_ms,
                      search_generation=self.search_generation,
                      conflict_budget=conflict_budget, native_seconds=0,
                      cnf_sha256=self.metadata['cnf_sha256'])

        def finish():
            report.update(online_seconds=time.perf_counter()-start,
                          group_additions=arithmetic.total_group_additions(), counts=dict(arithmetic.counts))
            return report

        if target is None:
            certificate = dict(columns=[], U=0, V=1, scalar=0,
                               terms=[dict(weight=1,u=0,v=1,row=[])])
            with arithmetic.phase('certificate_verification'):
                verify_certificate(self.curve,target,certificate,arithmetic)
            report.update(status='recovered',certificate=certificate,information_rank_gain=1,
                          recovery_source='identity_target')
            return finish()
        assumptions = [var if target[0] >> i & 1 else -var
                       for i,var in enumerate(self.bits['target_x'])]
        report['assumptions'] = assumptions
        interrupted = Event()

        def interrupt():
            interrupted.set()
            self.solver.interrupt()

        self.solver.conf_budget(-1 if conflict_budget is None else conflict_budget)
        before = self.solver.accum_stats()
        timer = Timer(timeout_ms/1000,interrupt)
        native_start = time.perf_counter()
        timer.start()
        try:
            status = self.solver.solve_limited(assumptions=assumptions,expect_interrupt=True)
        finally:
            # Joining prevents a late callback from interrupting the next query.
            timer.cancel()
            timer.join()
            self.solver.clear_interrupt()
        report.update(native_seconds=time.perf_counter()-native_start,
                      interrupt_requested=interrupted.is_set(),
                      statistics={key:value-before[key] for key,value in self.solver.accum_stats().items()})
        if status is None:
            report['reason'] = ('wall_interrupt' if interrupted.is_set() else
                                'conflict_budget' if conflict_budget is not None else 'backend_unknown')
            return finish()
        if not status:
            raise AssertionError('SAT exclusion contradicts complete signed-power coverage')
        witness = self.solver.get_model()
        if witness is None or sorted(map(abs,witness)) != list(range(1,self.cnf.variables+1)):
            raise AssertionError('SAT backend did not return a complete Boolean assignment')
        positive = {lit for lit in witness if lit > 0}

        def holds(lit):
            return (abs(lit) in positive) == (lit > 0)

        if not all(holds(lit) for lit in assumptions):
            raise AssertionError('SAT witness violates target assumptions')
        if not all(any(holds(lit) for lit in clause) for clause in self.cnf.clauses):
            raise AssertionError('SAT witness violates an original CNF clause')
        model = {name:sum(int(var in positive) << i for i,var in enumerate(ids))
                 for name,ids in self.bits.items()}
        if any(not 0 <= value < self.curve.p for value in model.values()):
            raise AssertionError('SAT witness has a noncanonical coordinate')
        with arithmetic.phase('model_verification'):
            signs, _ = lift_tree(arithmetic,self.tree,self.powers,target,model)
        certificate = signed_certificate(self.curve,self.powers,signs)
        with arithmetic.phase('certificate_verification'):
            verify_certificate(self.curve,target,certificate,arithmetic)
        report.update(status='recovered',certificate=certificate,information_rank_gain=1,
                      recovery_source='incremental_boolean_tree',model=model,signs=signs)
        return finish()


def solve_sat_powers(curve,target,shape='balanced',timeout_ms=2000,encoding='auto',conflict_budget=None):
    start = time.perf_counter()
    with IncrementalSATOracle(curve,shape,encoding) as oracle:
        report = oracle.query(target,timeout_ms,conflict_budget)
        report.update(oracle.metadata)
        report['group_additions'] += oracle.metadata['setup_group_additions']
        report['setup_charged'] = True
    report['seconds'] = time.perf_counter()-start
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--shape',choices=('balanced','chain'),default='balanced')
    parser.add_argument('--encoding',choices=('auto','fold','remainder'),default='auto')
    parser.add_argument('--query-ms',type=int,default=2000)
    parser.add_argument('--conflict-budget',type=int)
    args = parser.parse_args()
    curve,target = read_instance(json.loads(args.instance.read_text()))
    report = solve_sat_powers(curve,target,args.shape,args.query_ms,args.encoding,args.conflict_budget)
    report.update(curve=asdict(curve),target=target)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:report.get(key) for key in ('status','reason','seconds','setup_seconds','online_seconds')}))
    if report['status'] != 'recovered':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
