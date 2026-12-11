"""Parsimonious Boolean encoding, DAG validation, and informative recovery."""

import itertools
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from relation_oracle import Curve, verify_certificate
from toy_experiment import mul

try:
    import z3
    from counted_power_oracle import CNF, find_d4, read_dnnf, solve_counted_powers
except ImportError:
    z3 = None

try:
    D4 = find_d4() if z3 is not None else None
except FileNotFoundError:
    D4 = None


@unittest.skipIf(z3 is None, 'optional z3-solver is not installed')
class CountedEncodingTests(unittest.TestCase):
    def test_gate_encoding_has_exactly_one_extension(self):
        a, b, c = z3.Bools('a b c')
        expressions = (z3.And(a,b,c), z3.Or(a,b,c), z3.Xor(a,b), a == b,
                       z3.If(c,a,b), z3.Implies(a,b), z3.Not(a),
                       z3.And(a,z3.Or(b,c),z3.Implies(b,c)),
                       z3.BoolVal(True), z3.BoolVal(False), z3.And(), z3.Or())
        for expression in expressions:
            cnf = CNF([a,b,c])
            cnf.add(cnf.encode(expression))
            variables = [z3.Bool(f'cnf_{i}') for i in range(cnf.variables)]
            solver = z3.Solver()
            solver.add(*[z3.Or(*[variables[abs(lit)-1] if lit > 0 else
                                z3.Not(variables[abs(lit)-1]) for lit in row])
                         for row in cnf.clauses])
            for values in itertools.product((False,True), repeat=3):
                expected = z3.is_true(z3.simplify(z3.substitute(
                    expression, *[(atom,z3.BoolVal(value)) for atom,value in zip((a,b,c),values)])))
                solver.push()
                solver.add(*[atom == value for atom,value in zip(variables,values)])
                self.assertEqual(solver.check(), z3.sat if expected else z3.unsat)
                if expected:
                    model = solver.model()
                    solver.add(z3.Or(*[atom != model.eval(atom, model_completion=True)
                                       for atom in variables]))
                    self.assertEqual(solver.check(), z3.unsat, 'auxiliary extensions are not unique')
                solver.pop()

    def test_dnnf_counts_missing_variables_and_extracts_witness(self):
        self.assertEqual(read_dnnf('t 1 0\n', 3), (8,0,1))
        self.assertEqual(read_dnnf('f 1 0\n', 3), (0,0,1))
        # x1*x2 or !x1, with x3 globally free. Six full assignments.
        self.assertEqual(read_dnnf('o 1 0\nt 2 0\n1 2 1 2 0\n1 2 -1 0\n', 3), (6,3,2))
        # A shared terminal is permitted; variable supports remain disjoint.
        self.assertEqual(read_dnnf('a 1 0\nt 2 0\n1 2 1 0\n1 2 -2 0\n', 3), (2,1,2))

    def test_invalid_compilations_are_rejected(self):
        sources = ('a 1 0\n1 1 0\n', 't 2 0\n', 't 1 0\nf 1 0\n',
                   'o 1 0\nt 2 0\n1 2 1 0\n1 2 2 0\n',
                   'a 1 0\nt 2 0\n1 2 1 0\n1 2 1 0\n',
                   'a 1 0\na 2 0\nt 3 0\n1 2 1 0\n2 3 -1 0\n',
                   'o 1 0\nt 2 0\n1 2 4 0\n',
                   'o 1 0\nt 2 0\n1 2 1 -1 0\n')
        for source in sources:
            with self.assertRaises(AssertionError):
                read_dnnf(source, 3)

    def test_timeout_failure_and_false_witness_never_yield_relations(self):
        curve = Curve(5,2,1,7,(0,1))
        with patch('counted_power_oracle.find_d4', return_value='/fake/d4'):
            with patch('counted_power_oracle.subprocess.run',
                       side_effect=subprocess.TimeoutExpired('d4', .001)):
                result = solve_counted_powers(curve, curve.generator, timeout_ms=1)
            self.assertEqual((result['status'],result['reason']), ('incomplete','wall_timeout'))
            self.assertIsNone(result['certificate'])
            self.assertEqual(result['information_rank_gain'], 0)
            with patch('counted_power_oracle.subprocess.run', return_value=
                       subprocess.CompletedProcess('d4',1,'','backend error')):
                result = solve_counted_powers(curve, curve.generator)
            self.assertEqual(result['reason'], 'backend_failure')
            self.assertIn('backend error',result['backend_diagnostic'])
            self.assertIsNone(result['certificate'])

            def false_witness(command, **kwargs):
                variables = int(Path(command[2]).read_text().splitlines()[0].split()[2])
                literals = ' '.join(str(-i) for i in range(1,variables+1))
                Path(command[4]).write_text(f'o 1 0\nt 2 0\n1 2 {literals} 0\n')
                return subprocess.CompletedProcess(command,0,'','')

            with patch('counted_power_oracle.subprocess.run', side_effect=false_witness):
                with self.assertRaisesRegex(AssertionError, 'original CNF clause'):
                    solve_counted_powers(curve, curve.generator)

    def test_identity_and_invalid_domain(self):
        curve = Curve(5,2,1,7,(0,1))
        with patch('counted_power_oracle.find_d4', side_effect=AssertionError('unnecessary backend')):
            result = solve_counted_powers(curve, None)
        self.assertEqual(result['certificate']['scalar'], 0)
        self.assertTrue(verify_certificate(curve, None, result['certificate']))
        for options in (dict(timeout_ms=0),dict(memory_mb=127),dict(shape='bad'),dict(encoding='quotient')):
            with self.assertRaises(ValueError):
                solve_counted_powers(curve, curve.generator, **options)
        with self.assertRaisesRegex(ValueError,'invalid public target'):
            solve_counted_powers(curve, (0,0))


@unittest.skipIf(D4 is None, 'optional d4 compiler and z3-solver are not installed')
class CountedRecoveryTests(unittest.TestCase):
    def test_every_small_target_and_both_tree_shapes(self):
        for curve in (Curve(5,2,1,7,(0,1)), Curve(13,0,2,19,(1,4)), Curve(31,0,3,43,(1,2))):
            scalars = range(1,curve.order) if curve.order < 43 else (7,37)
            for scalar in scalars:
                target = mul(scalar,curve.generator,curve.p,curve.a)
                expected = sum(sum(sign*(1 << i) for i,sign in enumerate(signs)) % curve.order == scalar
                               for signs in itertools.product((-1,1),repeat=(curve.order-1).bit_length()))
                for shape in ('balanced','chain'):
                    result = solve_counted_powers(curve,target,shape,timeout_ms=5000,binary=D4)
                    self.assertEqual(result['status'],'recovered',result)
                    self.assertEqual(result['model_count'],expected)
                    self.assertEqual(result['certificate']['scalar'],scalar)
                    self.assertEqual(result['certificate']['V'],1)
                    self.assertTrue(verify_certificate(curve,target,result['certificate']))
                    self.assertGreaterEqual(result['seconds'],result['setup_seconds']+result['query_seconds'])
                    self.assertEqual(result['encoding'],'remainder' if curve.p == 5 else 'fold')


if __name__ == '__main__':
    unittest.main()
