"""Independent finite checks for rank and explicit-elimination cost restrictions."""

from itertools import product
import unittest

from audit_s3_search import anchored_matrices, audit_anchor, rank_and_determinant, split_costs, verify_path_permutation
from relation_oracle import Curve
from toy_experiment import add, mul


class SearchRestrictionTests(unittest.TestCase):
    def test_rank_and_determinant(self):
        for p in (2, 13, 19):
            self.assertEqual(rank_and_determinant([[0, 1], [1, 1]], p), (2, -1 % p))
            self.assertEqual(rank_and_determinant([[1, 1], [1, 1]], p), (1, 0))
            self.assertEqual(rank_and_determinant([[0, 1, 0], [0, 0, 1]], p), (2, None))
        with self.assertRaises(ValueError):
            rank_and_determinant([[1], [1, 2]], 13)

    def test_every_anchor_and_independent_point_sums(self):
        for curve in (Curve(13, 0, 2, 19, (1, 4)), Curve(31, 0, 3, 43, (1, 2))):
            for scalar in range(1, curve.order):
                anchor = mul(scalar, curve.generator, curve.p, curve.a)
                report = audit_anchor(curve, anchor)
                self.assertLessEqual(report['value_rank'], 3)
                self.assertEqual(report['indicator_nonzeros'], curve.order-2)
                abscissae, _, indicator = anchored_matrices(curve, anchor)
                representatives = {mul(i, curve.generator, curve.p, curve.a)[0]:
                                   mul(i, curve.generator, curve.p, curve.a)
                                   for i in range(1, (curve.order+1)//2)}
                negative = (anchor[0], -anchor[1] % curve.p)
                for i, x in enumerate(abscissae):
                    sums = (add(representatives[x], shift, curve.p, curve.a) for shift in (anchor, negative))
                    expected = {point[0] for point in sums if point is not None}
                    self.assertEqual({abscissae[j] for j, value in enumerate(indicator[i]) if value}, expected)

    def test_bad_matrix_and_anchor_rejected(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        xs, _, indicator = anchored_matrices(curve, curve.generator)
        indicator[0][0] ^= 1
        with self.assertRaises(AssertionError):
            verify_path_permutation(curve, curve.generator, xs, indicator)
        with self.assertRaises(ValueError):
            anchored_matrices(curve, None)
        with self.assertRaisesRegex(ValueError, 'odd subgroup order'):
            audit_anchor(Curve(5, 1, 0, 2, (0, 0)), (0, 0))

    def test_every_block_and_split_cost(self):
        for curve in (Curve(13, 0, 2, 19, (1, 4)), Curve(31, 0, 3, 43, (1, 2))):
            digits = (curve.order-1).bit_length()
            for length in range(1, digits):
                for lower in range(digits-length+1):
                    roots = set()
                    for signs in product((-1, 1), repeat=length):
                        scalar = sum(sign*(1 << (lower+i)) for i, sign in enumerate(signs)) % curve.order
                        point = mul(scalar, curve.generator, curve.p, curve.a)
                        self.assertIsNotNone(point)
                        roots.add(point[0])
                    self.assertEqual(len(roots), 1 << (length-1))
        for order in (5, 7, 19, 43, 541, 2113, 32707, (1 << 256)-189):
            digits = (order-1).bit_length()
            cuts = split_costs(order)
            best = min(cut['total_roots'] for cut in cuts)
            self.assertEqual(best, (1 << (digits//2-1))+(1 << ((digits+1)//2-1)))
            self.assertGreater(best*best, order)


if __name__ == '__main__':
    unittest.main()
