"""Sanity checks for the direct-S5 finite contraction audit."""

import unittest

if __package__:
    from .audit_p256_s5_contraction import build_report
else:
    from audit_p256_s5_contraction import build_report


class P256S5ContractionAuditTests(unittest.TestCase):
    def test_coset_parameterized_s5_network_meets_structure_gate_but_not_work_gate(self):
        report = build_report()
        raw = report["raw_256_bit_encoding"]
        network = report["coset_parameterized_encoding"]
        finite = report["finite_recursion_audit"]
        gate = report["work_gate"]
        self.assertEqual(raw["edge_count"], 2048)
        self.assertEqual(raw["maximum_degree"], 1024)
        self.assertFalse(raw["degree_condition_holds"])
        self.assertEqual(network["index_bits_per_leaf"], 53)
        self.assertEqual(network["edge_count"], 424)
        self.assertEqual(network["maximum_degree"], 212)
        self.assertTrue(network["degree_condition_holds"])
        self.assertEqual(network["ring_precision_bits_P0"], 213)
        self.assertLess(network["ring_precision_bits_P0"], network["edge_count"])
        self.assertEqual(network["prefix_self_reduction_contractions"], 213)
        self.assertEqual(network["formal_asymptotic_leaf_threshold_H"], 142)
        self.assertFalse(finite["finite_recursion_conditions_possible_at_this_size"])
        self.assertAlmostEqual(
            finite["fallback_work_exponent_minus_oracle_budget_bits"], 399,
            delta=0.01)
        self.assertLess(gate["log2_max_oracle_D_for_pollard_rho_comparison"], 25.1)
        self.assertLess(gate["log2_max_single_contraction_if_all_prefix_queries_cost_the_same"], 17.4)
        self.assertNotIn("leaf_cap_minus_oracle_budget_bits", gate)


if __name__ == "__main__":
    unittest.main()
