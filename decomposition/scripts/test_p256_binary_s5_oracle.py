"""Structural checks for the coset-parameterized P-256 S5 template."""

import unittest

if __package__:
    from .binary_hashed_s3_oracle import gf2_rank
    from .build_p256_binary_s5_oracle import build_spec
else:
    from binary_hashed_s3_oracle import gf2_rank
    from build_p256_binary_s5_oracle import build_spec


class P256BinaryS5OracleTests(unittest.TestCase):
    def test_affine_indices_reconstruct_exact_syndrome_cosets(self):
        spec = build_spec(seed=256)
        bases = spec["factor_bases"]["bases"]
        self.assertEqual([base["partition"] for base in bases], [0, 1, 2, 3])
        for base in bases:
            particular = int(base["particular_hex"], 16)
            basis = [int(value, 16) for value in base["xor_basis_hex"]]
            rows = [int(value, 16) for value in base["syndrome_rows_hex"]]
            offset = int(base["syndrome_offset_hex"], 16)
            self.assertEqual(len(basis), 53)
            self.assertEqual(gf2_rank(basis), 53)
            self.assertEqual(len(rows), 203)
            for row_index, row in enumerate(rows):
                expected = (offset >> row_index) & 1
                self.assertEqual((row & particular).bit_count() & 1, expected)
                self.assertTrue(all((row & vector).bit_count() % 2 == 0
                                    for vector in basis))

    def test_network_fits_structural_parameters_but_keeps_the_work_gate(self):
        spec = build_spec(seed=256)
        network = spec["decomposition_network"]
        gate = spec["P256_work_gate_leading_exponents"]
        self.assertEqual(network["edge_count"], 424)
        self.assertEqual(network["maximum_degree"], 212)
        self.assertTrue(network["degree_condition_holds"])
        self.assertEqual(network["ring_precision_bits_P0"], 213)
        self.assertLess(network["ring_precision_bits_P0"], network["edge_count"])
        self.assertEqual(network["witness_extraction"]["contraction_queries"], 213)
        self.assertLess(gate["log2_max_oracle_D_for_pollard_rho_comparison"], 25.1)
        self.assertIn("a full P-256 discrete-log recovery", spec["not_yet_provided"])


if __name__ == "__main__":
    unittest.main()
