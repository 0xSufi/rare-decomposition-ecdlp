"""Checks that the generic contraction bound is compared consistently."""

import unittest

from audit_p256_generic_contraction import audit_arity


class GenericContractionAuditTests(unittest.TestCase):
    def test_four_summand_formal_threshold_is_not_a_finite_work_bound(self):
        result = audit_arity(4)
        self.assertEqual(result["network_edges"], 3072)
        self.assertEqual(result["lambda_ceil_log2_edges"], 12)
        self.assertEqual(result["formal_asymptotic_leaf_threshold_H"], 1024)
        self.assertAlmostEqual(result["max_oracle_log2_budget_to_beat_pollard"], 25.6,
                               delta=0.01)
        finite = result["finite_recursion_audit"]
        self.assertFalse(finite["finite_recursion_conditions_possible_at_this_size"])
        self.assertEqual(finite["generic_direct_sum_fallback_work_exponent"], 3072)
        self.assertGreater(finite["generic_fallback_exponent_minus_oracle_budget_bits"], 3000)
        self.assertNotIn("leaf_allowance_minus_oracle_budget_bits", result)

    def test_finite_packing_conditions_fail_for_audited_arities(self):
        rows = [audit_arity(m) for m in range(4, 25)]
        self.assertTrue(all(row["formal_asymptotic_leaf_threshold_H"] >= 1024
                            for row in rows))
        self.assertTrue(all(row["max_oracle_log2_budget_to_beat_pollard"] < 128
                            for row in rows))
        self.assertTrue(all(not row["finite_recursion_audit"]["finite_recursion_conditions_possible_at_this_size"]
                            for row in rows))


if __name__ == "__main__":
    unittest.main()
