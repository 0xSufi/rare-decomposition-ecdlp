#!/usr/bin/env python3
"""Recover a V=1 relation by compiling a Boolean S3 tree to decision-DNNF.

Gate definitions are full equivalences. Compilation and witness discovery are
charged; a small compiled representation supplies no search-cost bound.
This optional experiment needs z3-solver and the pinned d4 compiler.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import tempfile
import time
import z3

if __package__:
    from .coordinate_oracle import FieldCircuit
    from .relation_oracle import Arithmetic, read_instance, verify_certificate
    from .s3_common import validate_curve_domain
    from .s3_oracle import s3_constraint
    from .signed_power_oracle import build_tree, lift_tree, signed_certificate
else:
    from coordinate_oracle import FieldCircuit
    from relation_oracle import Arithmetic, read_instance, verify_certificate
    from s3_common import validate_curve_domain
    from s3_oracle import s3_constraint
    from signed_power_oracle import build_tree, lift_tree, signed_certificate


def find_d4(explicit=None):
    requested = explicit or os.environ.get('D4_BIN')
    if requested:
        path = shutil.which(str(requested))
        if path:
            return str(Path(path).resolve())
        raise FileNotFoundError(f'd4 compiler not found: {requested}')
    local = Path(__file__).resolve().parents[1]/'build/tools/d4/build-compiler/compiler'
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)
    raise FileNotFoundError('build the d4 compiler and set D4_BIN to its executable')


class CNF:
    def __init__(self, inputs):
        self.variables = len(inputs)
        self.clauses = []
        self.literals = {atom.get_id(): i+1 for i, atom in enumerate(inputs)}
        self.one = self.fresh()
        self.add(self.one)

    def fresh(self):
        self.variables += 1
        return self.variables

    def add(self, *literals):
        values = set(literals)
        if any(-value in values for value in values):
            return
        self.clauses.append(tuple(sorted(values, key=lambda value: (abs(value), value))))

    def xor(self, a, b):
        out = self.fresh()
        for row in ((-a,-b,-out), (a,b,-out), (a,-b,out), (-a,b,out)):
            self.add(*row)
        return out

    def encode(self, root):
        pending = [(root, False)]
        while pending:
            node, ready = pending.pop()
            key = node.get_id()
            if key in self.literals:
                continue
            if not ready:
                pending.append((node, True))
                pending.extend((child, False) for child in reversed(node.children()))
                continue
            children = [self.literals[child.get_id()] for child in node.children()]
            kind = node.decl().kind()
            if z3.is_true(node):
                out = self.one
            elif z3.is_false(node):
                out = -self.one
            elif kind == z3.Z3_OP_NOT:
                out = -children[0]
            elif kind in (z3.Z3_OP_AND, z3.Z3_OP_OR):
                if not children:
                    out = self.one if kind == z3.Z3_OP_AND else -self.one
                elif len(children) == 1:
                    out = children[0]
                else:
                    out = self.fresh()
                    if kind == z3.Z3_OP_AND:
                        for child in children:
                            self.add(-out, child)
                        self.add(out, *(-child for child in children))
                    else:
                        for child in children:
                            self.add(out, -child)
                        self.add(-out, *children)
            elif kind in (z3.Z3_OP_XOR, z3.Z3_OP_EQ, z3.Z3_OP_IFF):
                assert len(children) >= 2
                out = children[0]
                for child in children[1:]:
                    out = self.xor(out, child)
                if kind != z3.Z3_OP_XOR:
                    assert len(children) == 2
                    out = -out
            elif kind == z3.Z3_OP_ITE:
                c, a, b = children
                out = self.fresh()
                for row in ((-c,-a,out),(-c,a,-out),(c,-b,out),(c,b,-out)):
                    self.add(*row)
            elif kind == z3.Z3_OP_IMPLIES:
                a, b = children
                out = self.fresh()
                self.add(out, a)
                self.add(out, -b)
                self.add(-out, -a, b)
            else:
                raise AssertionError(f'unexpected Boolean node: {node.decl()}')
            self.literals[key] = out
        return self.literals[root.get_id()]

    def source(self):
        return f'p cnf {self.variables} {len(self.clauses)}\n'+''.join(
            ' '.join(map(str, row))+' 0\n' for row in self.clauses)


def compile_cnf(curve, target, shape='balanced', encoding='auto', arithmetic=None,
                symbolic_target=False):
    arithmetic = arithmetic or Arithmetic(curve)
    powers = [curve.generator]
    with arithmetic.phase('power_setup'):
        for _ in range((curve.order-1).bit_length()-1):
            powers.append(arithmetic.add(powers[-1], powers[-1]))
    if symbolic_target and target is not None:
        raise ValueError('a reusable formula must be compiled without a target')
    tree, names, equations = build_tree(powers, ('target_x', None) if symbolic_target else target, shape)
    if symbolic_target:
        names.append('target_x')
    solver = z3.Solver()
    if encoding == 'auto':
        encoding = ('fold' if 3*((1 << curve.p.bit_length())-curve.p) <= 1 << curve.p.bit_length()
                    else 'remainder')
    if encoding not in ('fold', 'remainder'):
        raise ValueError('counting requires functional fold or remainder arithmetic')
    field = FieldCircuit(curve.p, solver, encoding)
    inputs, coordinate_bits, values = [], {}, {}
    for name in names:
        bits = [z3.Bool(f'input_{name}_{i}') for i in range(field.width)]
        coordinate_bits[name] = list(range(len(inputs)+1, len(inputs)+len(bits)+1))
        inputs.extend(bits)
        value = z3.Concat(*[z3.If(bit, z3.BitVecVal(1,1), z3.BitVecVal(0,1)) for bit in reversed(bits)])
        values[name] = value
        solver.add(z3.ULT(value, curve.p))
    for equation in equations:
        solver.add(s3_constraint(field, curve, *(values[arg] if isinstance(arg,str)
                                               else field.constant(arg) for arg in equation)))
    # A reusable formula must not inherit allocation-dependent Boolean ordering
    # from earlier targets in Z3's global context. Preserve the existing fixed-
    # target path; isolate only the new target-independent compilation mode.
    if symbolic_target:
        context = z3.Context()
        inputs = [atom.translate(context) for atom in inputs]
        goal = z3.Goal(ctx=context)
        goal.add(*(assertion.translate(context) for assertion in solver.assertions()))
        blasted = z3.Then(z3.Tactic('simplify',ctx=context),z3.Tactic('bit-blast',ctx=context))(goal)
    else:
        goal = z3.Goal()
        goal.add(*solver.assertions())
        blasted = z3.Then('simplify', 'bit-blast')(goal)
    assert len(blasted) == 1
    cnf = CNF(inputs)
    for assertion in blasted[0]:
        cnf.add(cnf.encode(assertion))
    return cnf, coordinate_bits, tree, powers, dict(encoding=encoding, field_products=field.products,
                                                   field_variables=len(names), s3_equations=len(equations))


def read_dnnf(source, variables):
    nodes, edges = {}, {}
    for line in source.splitlines():
        fields = line.split()
        if not fields or fields[0] == 'c':
            continue
        assert fields[-1] == '0'
        if fields[0] in ('a', 'o', 't', 'f'):
            assert len(fields) == 3
            index = int(fields[1]); assert index not in nodes
            nodes[index] = fields[0]; edges.setdefault(index, [])
        else:
            parent, child = map(int, fields[:2])
            literals = list(map(int, fields[2:-1]))
            assert all(0 < abs(lit) <= variables for lit in literals)
            edges.setdefault(parent, []).append((child, literals))
    evaluated, visiting, pending = {}, set(), [(1, False)]
    while pending:
        index, ready = pending.pop()
        if index in evaluated:
            continue
        if not ready:
            assert index in nodes and index not in visiting
            visiting.add(index)
            pending.append((index, True))
            pending.extend((child, False) for child, _ in reversed(edges[index]))
            continue
        kind, branches = nodes[index], []
        visiting.remove(index)
        for child, literals in edges[index]:
            count, support, positive = evaluated[child]
            units = set(literals)
            assert not any(-lit in units for lit in units)
            unit_support = sum(1 << (abs(lit)-1) for lit in units)
            assert not support & unit_support
            branches.append((count, support | unit_support,
                             positive | sum(1 << (lit-1) for lit in units if lit > 0), units))
        if kind in ('t', 'f'):
            assert not branches
            evaluated[index] = (int(kind == 't'), 0, 0)
        elif kind == 'a':
            count, support, positive = 1, 0, 0
            for n, s, p, _ in branches:
                assert not support & s
                count *= n; support |= s; positive |= p
            evaluated[index] = (count, support, positive)
        else:
            for i, branch in enumerate(branches):
                for other in branches[i+1:]:
                    assert any(-lit in other[3] for lit in branch[3]), 'OR branches are not visibly deterministic'
            support, count, positive = 0, 0, 0
            for _, s, _, _ in branches:
                support |= s
            found = False
            for n, s, p, _ in branches:
                count += n << ((support & ~s).bit_count())
                if n and not found:
                    positive, found = p, True
            evaluated[index] = (count, support, positive)
    count, support, positive = evaluated[1]
    return count << (variables-support.bit_count()), positive, len(evaluated)


def solve_counted_powers(curve, target, shape='balanced', timeout_ms=2000, memory_mb=2048,
                         encoding='auto', binary=None):
    start = time.perf_counter()
    if not 3 < curve.p < 2**31 or curve.order < 5 or timeout_ms < 1 or memory_mb < 128:
        raise ValueError('need 3 < p < 2**31, order at least five, positive time, and at least 128 MiB')
    if shape not in ('balanced', 'chain') or encoding not in ('auto', 'fold', 'remainder'):
        raise ValueError('unsupported counted-tree shape or arithmetic encoding')
    arithmetic = Arithmetic(curve)
    with arithmetic.phase('input_validation'):
        validate_curve_domain(curve, arithmetic)
        if not curve.contains(target) or arithmetic.mul(curve.order, target) is not None:
            raise ValueError('invalid public target')
    report = dict(status='incomplete', reason='', certificate=None, information_rank_gain=0,
                  recovery_source=None, shape=shape, query_ms_budget=timeout_ms,
                  address_space_mb=memory_mb, z3_version=z3.get_version_string())

    def finish():
        report.update(seconds=time.perf_counter()-start, group_additions=arithmetic.total_group_additions(),
                      counts=dict(arithmetic.counts))
        return report

    if target is None:
        certificate = dict(columns=[], U=0, V=1, scalar=0,
                           terms=[dict(weight=1,u=0,v=1,row=[])])
        verify_certificate(curve, target, certificate, arithmetic)
        report.update(status='recovered', certificate=certificate, information_rank_gain=1,
                      recovery_source='identity_target')
        return finish()
    executable = find_d4(binary)
    cnf, bits, tree, powers, metadata = compile_cnf(curve, target, shape, encoding, arithmetic)
    source = cnf.source()
    report.update(metadata, input_bits=sum(map(len,bits.values())), cnf_variables=cnf.variables,
                  cnf_clauses=len(cnf.clauses), cnf_bytes=len(source.encode()),
                  cnf_sha256=hashlib.sha256(source.encode()).hexdigest(), input_mapping=bits, points=powers)
    with tempfile.TemporaryDirectory(prefix='d4-s3-') as directory:
        path = Path(directory)
        (path/'input.cnf').write_text(source)
        report['setup_seconds'] = time.perf_counter()-start
        command = [executable, '-i', str(path/'input.cnf'), '--compiler.dump-file', str(path/'output.nnf'),
                   '--preproc.auto-config=false', '--dpll.cache.bucket.sizeFirstPage=67108864',
                   '--dpll.cache.bucket.sizeAdditionalPage=67108864']
        report['backend_options'] = command[5:]

        def limit_memory():
            resource.setrlimit(resource.RLIMIT_AS, (memory_mb*1024**2, memory_mb*1024**2))

        query_start = time.perf_counter()
        try:
            run = subprocess.run(command, capture_output=True, text=True, timeout=timeout_ms/1000,
                                 preexec_fn=limit_memory)
        except subprocess.TimeoutExpired:
            report.update(reason='wall_timeout', query_seconds=time.perf_counter()-query_start)
            return finish()
        report['query_seconds'] = time.perf_counter()-query_start
        if run.returncode or not (path/'output.nnf').exists():
            report.update(reason='backend_failure', backend_exit_code=run.returncode,
                          backend_diagnostic=(run.stdout+run.stderr)[-1500:])
            return finish()
        decode_start = time.perf_counter()
        compiled = (path/'output.nnf').read_text()
        count, positive, nodes = read_dnnf(compiled, cnf.variables)
        if count not in (1,2):
            raise AssertionError('compiled count contradicts complete signed-power coverage')
        if not all(any(bool(positive >> (abs(lit)-1) & 1) == (lit > 0) for lit in row) for row in cnf.clauses):
            raise AssertionError('compiled witness violates an original CNF clause')
        model = {name:sum(int(bool(positive >> (var-1) & 1)) << i for i,var in enumerate(ids))
                 for name, ids in bits.items()}
        if any(not 0 <= value < curve.p for value in model.values()):
            raise AssertionError('decoded field coordinate is not canonical')
        with arithmetic.phase('model_verification'):
            signs, scalar = lift_tree(arithmetic, tree, powers, target, model)
        digits = (curve.order-1).bit_length()
        first = ((scalar+(1 << digits)-1)*pow(2,-1,curve.order)) % curve.order
        if count != 1+int(first+curve.order < 1 << digits):
            raise AssertionError('compiled count disagrees with the verified scalar representation count')
        certificate = signed_certificate(curve, powers, signs)
        with arithmetic.phase('certificate_verification'):
            verify_certificate(curve, target, certificate, arithmetic)
        report.update(status='recovered', certificate=certificate, information_rank_gain=1,
                      recovery_source='counted_boolean_tree', model=model, signs=signs,
                      model_count=count, dnnf_nodes=nodes, dnnf_bytes=len(compiled.encode()),
                      dnnf_sha256=hashlib.sha256(compiled.encode()).hexdigest(),
                      decode_seconds=time.perf_counter()-decode_start)
    return finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shape', choices=('balanced','chain'), default='balanced')
    parser.add_argument('--encoding', choices=('auto','fold','remainder'), default='auto')
    parser.add_argument('--query-ms', type=int, default=2000)
    parser.add_argument('--memory-mb', type=int, default=2048)
    parser.add_argument('--d4')
    args = parser.parse_args()
    curve, target = read_instance(json.loads(args.instance.read_text()))
    report = solve_counted_powers(curve, target, args.shape, args.query_ms, args.memory_mb,
                                  args.encoding, args.d4)
    report.update(curve=asdict(curve), target=target)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:report.get(key) for key in ('status','reason','seconds','model_count','dnnf_nodes')}))


if __name__ == '__main__':
    main()
