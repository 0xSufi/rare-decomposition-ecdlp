"""Structural and work-gate checks for the P-256 oracle template."""

import math
import unittest

from build_p256_binary_orbit_oracle import (P, R, build_spec)
from relation_oracle import Curve
from toy_experiment import mul


class P256BinaryOrbitTemplateTests(unittest.TestCase):
    def test_network_and_effective_base_size_are_consistent(self):
        spec = build_spec(seed=256)
        network = spec["decomposition_network"]
        bases = spec["factor_bases"]
        gate = spec["P256_work_gate_leading_exponents"]

        self.assertEqual(spec["status"], "conditional_template_only")
        self.assertEqual(bases["expected_full_point_size"], "(r-1)/2^205")
        self.assertEqual(bases["candidate_affine_subspace_dimension"], 53)
        self.assertEqual(bases["candidate_enumeration_per_base"], 1 << 53)
        self.assertAlmostEqual(bases["expected_size_log2"], math.log2(R-1)-205)
        self.assertEqual(bases["tag_hash"]["degree"], 7)
        self.assertEqual(len(bases["tag_hash"]["coefficients_hex"]), 8)
        self.assertEqual([base["partition"] for base in bases["hashes"]],
                         [0, 1, 2, 3])
        self.assertTrue(all(base["syndrome_k"] == 203 for base in bases["hashes"]))
        self.assertEqual(bases["seed_filter"].split(";")[0],
                         "the four distinct tag labels make orbit sets disjoint by construction")
        self.assertAlmostEqual(gate["log2_B_effective"], bases["expected_size_log2"])
        self.assertAlmostEqual(gate["log2_relation_attempts_suppressed_constants"],
                               math.log2(R)-3*bases["expected_size_log2"])
        self.assertAlmostEqual(gate["log2_sparse_linear_algebra_suppressed_constants"],
                               2*bases["expected_size_log2"])
        self.assertEqual(network["edge_count"], 3072)
        self.assertEqual(network["vertex_count"], 1543)
        self.assertTrue(network["degree_condition_holds"])
        self.assertEqual(network["ring_precision_bits_P0"], 1537)
        self.assertLess(network["ring_precision_bits_P0"], network["edge_count"])
        self.assertEqual(len(spec["not_yet_provided"]), 3)
        self.assertEqual(spec["not_yet_provided"][0],
                         "execution of the Boolean tensor contraction on this 3072-edge network")

    def test_p256_generator_satisfies_curve_and_order_equations(self):
        spec = build_spec(seed=256)
        curve_info = spec["curve"]
        curve = Curve(P, int(curve_info["a_hex"], 16),
                      int(curve_info["b_hex"], 16), R,
                      (int(curve_info["generator_x_hex"], 16),
                       int(curve_info["generator_y_hex"], 16)))
        self.assertNotEqual((4*curve.a**3 + 27*curve.b**2) % P, 0)
        self.assertTrue(curve.contains(curve.generator))
        self.assertIsNone(mul(R, curve.generator, P, curve.a))


if __name__ == "__main__":
    unittest.main()
