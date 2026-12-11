"""Exact hash and decomposition checks for binary x-orbit bases."""

import random
import unittest
from itertools import permutations, product

try:
    import z3
except ImportError:
    z3 = None

from binary_hashed_s3_oracle import (BinaryHashedS3Oracle,
                                     BinaryLinearXOrbitBase,
                                     BinaryPolynomialTagHash,
                                     _gf2_mul_bitvec, _gf2_poly_mul,
                                     _affine_solution_space,
                                     is_irreducible_binary_polynomial,
                                     exhaustive_coverage, gf2_rank,
                                     random_disjoint_binary_bases,
                                     random_nonempty_partitioned_bases)
from relation_oracle import Curve
from toy_experiment import add, curve_points


class BinaryHashTests(unittest.TestCase):
    def test_unconditioned_affine_hash_is_exactly_pairwise_independent(self):
        n, k = 3, 2
        matrix_rows = [(row0, row1) for row0 in range(1 << n)
                       for row1 in range(1 << n)]
        seeds = [(rows, offset) for rows in matrix_rows for offset in range(1 << k)]

        def selected(rows, offset, x):
            syndrome = sum((((row & x).bit_count() & 1) ^ ((offset >> i) & 1)) << i
                           for i, row in enumerate(rows))
            return syndrome == 0

        for x in range(1 << n):
            count = sum(selected(rows, offset, x) for rows, offset in seeds)
            self.assertEqual(count/len(seeds), 1/(1 << k))
        for x in range(1 << n):
            for y in range(x+1, 1 << n):
                count = sum(selected(rows, offset, x) and selected(rows, offset, y)
                            for rows, offset in seeds)
                self.assertEqual(count/len(seeds), 1/(1 << (2*k)))

    def test_linear_system_enumeration_matches_membership(self):
        curve = Curve(31, 0, 3, 43, (1, 2))
        rows, offset = (0b00101, 0b01011, 0b10110), 0b101
        self.assertEqual(gf2_rank(rows), 3)
        base = BinaryLinearXOrbitBase(curve.p, 5, rows, offset)
        enumerated = set(base.candidate_xs(max_candidates=16))
        expected = {x for x in range(1 << 5) if base.contains_x(x)}
        self.assertEqual(enumerated, expected)
        particular, nullspace = _affine_solution_space(rows, offset, 5)
        self.assertEqual(len(enumerated), 1 << len(nullspace))
        self.assertIn(particular, enumerated)

    def test_random_bases_are_sign_closed_and_pairwise_disjoint(self):
        curve = Curve(31, 0, 3, 43, (1, 2))
        bases, _ = random_disjoint_binary_bases(curve, 2, random.Random(29),
                                                max_candidates=32)
        xs = [set(base.selected_xs(curve, max_candidates=32)) for base in bases]
        self.assertTrue(all(xs_i for xs_i in xs))
        for i in range(4):
            self.assertEqual(bases[i].rank, bases[i].k)
            for j in range(i):
                self.assertFalse(xs[i] & xs[j])

    def test_degree_d_polynomial_tags_are_d_plus_one_wise_independent(self):
        modulus = 0b111  # x^2+x+1
        self.assertTrue(is_irreducible_binary_polynomial(modulus, 2))
        polynomials = [BinaryPolynomialTagHash(2, modulus, coefficients, 1)
                       for coefficients in product(range(4), repeat=4)]
        for width in range(1, 5):
            for xs in permutations(range(4), width):
                counts = {}
                for polynomial in polynomials:
                    labels = tuple(polynomial.tag(x) for x in xs)
                    counts[labels] = counts.get(labels, 0)+1
                self.assertEqual(set(counts.values()), {1 << (8-width)})

    @unittest.skipIf(z3 is None, "optional z3-solver dependency is not installed")
    def test_symbolic_gf2_multiply_matches_integer_field_multiply(self):
        n, modulus = 5, 0b100101  # x^5+x^2+1
        self.assertTrue(is_irreducible_binary_polynomial(modulus, n))
        left, right = z3.BitVecs("gf2_left gf2_right", n)
        expression = _gf2_mul_bitvec(left, right, modulus, n)
        for a in range(1 << n):
            for b in range(1 << n):
                actual = z3.simplify(z3.substitute(
                    expression, (left, z3.BitVecVal(a, n)),
                    (right, z3.BitVecVal(b, n)))).as_long()
                self.assertEqual(actual, _gf2_poly_mul(a, b, modulus))

    def test_polynomial_tag_bases_are_disjoint_without_overlap_rejection(self):
        curve = Curve(31, 0, 3, 43, (1, 2))
        bases, _ = random_nonempty_partitioned_bases(
            curve, 2, random.Random(291), max_candidates=16)
        self.assertEqual([base.partition for base in bases], [0, 1, 2, 3])
        self.assertEqual(bases[0].tag_hash.degree, 7)
        self.assertEqual(bases[0].tag_hash.output_bits, 2)
        for x in range(curve.p):
            self.assertLessEqual(sum(base.contains_x(x) for base in bases), 1)
        self.assertTrue(all(base.selected_xs(curve, max_candidates=16)
                            for base in bases))


@unittest.skipIf(z3 is None, "optional z3-solver dependency is not installed")
class BinaryHashedS3Tests(unittest.TestCase):
    def test_all_targets_match_exhaustive_sign_closed_coverage(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        bases, _ = random_nonempty_partitioned_bases(
            curve, 1, random.Random(420), max_candidates=16)
        covered = exhaustive_coverage(curve, bases)
        oracle = BinaryHashedS3Oracle(curve, bases, encoding="fold", timeout_ms=10000)
        for target in curve_points(curve.p, curve.a, curve.b):
            if target is None:
                continue
            result = oracle.decompose(target)
            self.assertNotEqual(result["status"], "unknown", result)
            self.assertEqual(result["status"] == "sat", target in covered,
                             (target, covered, result))
            if result["status"] == "sat":
                total = None
                for point in result["points"]:
                    total = add(total, point, curve.p, curve.a)
                self.assertEqual(total, target)


if __name__ == "__main__":
    unittest.main()
