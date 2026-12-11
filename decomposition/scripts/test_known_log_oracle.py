"""Coverage, extraction, boundary, and optional coordinate-circuit checks."""

from copy import deepcopy
import importlib.util
from itertools import product
import unittest

from known_log_oracle import (BoundedBSGS, BoundedCoordinate, RadixBasis, certificate_for,
                              solve_known_logs, verify_known_log_certificate)
from relation_oracle import Arithmetic, Curve, CURVES
from toy_experiment import mul


HAS_Z3 = importlib.util.find_spec("z3") is not None


class KnownLogTests(unittest.TestCase):
    def test_radix_coverage_and_same_base_collapse(self):
        for order, radix, arity in ((19, 2, 4), (19, 3, 4), (541, 3, 4), (541, 5, 4)):
            basis = RadixBasis(order, radix, arity)
            tuples = list(product(range(radix), repeat=arity))
            radix_sums = {sum(d*radix**i for i, d in enumerate(digits)) % order for digits in tuples}
            same_sums = {sum(digits) % order for digits in tuples}
            self.assertEqual(radix_sums, set(range(basis.limit)))
            self.assertEqual(len(same_sums), min(order, arity*(radix-1)+1))
            for scalar in range(basis.limit):
                self.assertEqual(basis.decode(basis.digits(scalar)), scalar)

    def test_bounded_bsgs_all_targets_all_interval_lengths(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        for limit in range(1, curve.order+1):
            for width in (1, 3, 7):
                oracle = BoundedBSGS(Arithmetic(curve), limit, width)
                for scalar in range(curve.order):
                    result = oracle.decompose(mul(scalar, curve.generator, curve.p, curve.a))
                    self.assertEqual(result["status"], "sat" if scalar < limit else "unsat")
                    self.assertEqual(result["scalar"], scalar if scalar < limit else None)

    def test_partial_last_rectangle_is_not_a_witness(self):
        curve = CURVES[0]
        arithmetic = Arithmetic(curve)
        oracle = BoundedBSGS(arithmetic, 10, 4)
        for scalar in (10, 11):
            self.assertEqual(oracle.decompose(mul(scalar, curve.generator, curve.p, curve.a))["status"], "unsat")
        self.assertEqual(arithmetic.counts["preprocessing_group_additions"], 4)
        self.assertEqual(arithmetic.counts["query_group_additions"], 4)

    def test_direct_recovery_all_scalars_and_tampering(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        for scalar in range(curve.order):
            target = mul(scalar, curve.generator, curve.p, curve.a)
            for radix, arity in ((2, 2), (2, 4), (3, 4)):
                result = solve_known_logs(curve, target, radix, arity)
                self.assertEqual(result["status"], "recovered")
                self.assertEqual(result["elimination_operations"], 0)
                self.assertEqual(result["certificate"]["scalar"], scalar)
                self.assertEqual(result["certificate"]["V"], 1)
                self.assertTrue(verify_known_log_certificate(curve, target, result["certificate"]))
        original = certificate_for(curve, RadixBasis(19, 2, 4), 2, 16)
        target = mul(18, curve.generator, curve.p, curve.a)
        self.assertTrue(verify_known_log_certificate(curve, target, original))
        for field in ("digits", "offset", "V"):
            modified = deepcopy(original)
            if field == "digits":
                modified["known_log_witness"]["digits"] = (1, 1, 0, 0)
            elif field == "offset":
                modified["known_log_witness"]["offset"] = 15
            else:
                modified["V"] = 0
            with self.assertRaises(ValueError):
                verify_known_log_certificate(curve, target, modified)

    def test_incomplete_window_budget_and_invalid_inputs(self):
        curve = CURVES[0]
        target = mul(100, curve.generator, curve.p, curve.a)
        result = solve_known_logs(curve, target, radix=2, arity=4, max_windows=1)
        self.assertEqual(result["status"], "incomplete")
        self.assertIsNone(result["certificate"])
        with self.assertRaises(ValueError):
            RadixBasis(19, 1, 4)
        with self.assertRaises(ValueError):
            RadixBasis(19, 2, 4).digits(16)
        with self.assertRaises(ValueError):
            RadixBasis(19, 3, 4).decode((2, 2, 2, 2))
        with self.assertRaises(ValueError):
            solve_known_logs(curve, (0, 0))
        with self.assertRaises(ValueError):
            solve_known_logs(curve, target, max_windows=0)

    @unittest.skipUnless(HAS_Z3, "optional z3-solver dependency is not installed")
    def test_simplified_coordinate_chain_all_targets(self):
        # Non-power-of-two intervals and the last order boundary exercise the
        # proof that active nonzero prefixes never double or cancel a [2^j]G.
        for curve, limits in ((Curve(7, 0, 3, 13, (1, 2)), range(1, 14)),
                              (Curve(13, 0, 2, 19, (1, 4)), (1, 2, 3, 7, 8, 16, 18, 19))):
            for encoding in ("fold", "quotient"):
                for limit in limits:
                    oracle = BoundedCoordinate(Arithmetic(curve), limit, encoding, timeout_ms=5000)
                    self.assertLessEqual(len(oracle.powers), max(1, (limit-1).bit_length()))
                    for scalar in range(curve.order):
                        result = oracle.decompose(mul(scalar, curve.generator, curve.p, curve.a))
                        self.assertEqual(result["status"], "sat" if scalar < limit else "unsat")
                        self.assertEqual(result["scalar"], scalar if scalar < limit else None)

    @unittest.skipUnless(HAS_Z3, "optional z3-solver dependency is not installed")
    def test_coordinate_unknown_is_not_absence_and_recovery_is_verified(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        target = mul(7, curve.generator, curve.p, curve.a)
        oracle = BoundedCoordinate(Arithmetic(curve), 16, timeout_ms=5000)
        oracle.solver.set(rlimit=1)
        limited = oracle.decompose(target)
        self.assertEqual(limited["status"], "unknown")
        self.assertTrue(limited["reset_after_unknown"])
        self.assertEqual(oracle.decompose(target)["scalar"], 7)
        result = solve_known_logs(curve, target, radix=2, engine="smt-fold", timeout_ms=5000)
        self.assertEqual(result["status"], "recovered")
        self.assertTrue(verify_known_log_certificate(curve, target, result["certificate"]))


if __name__ == "__main__":
    unittest.main()
