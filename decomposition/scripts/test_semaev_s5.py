"""Exhaustive small-curve validation of the resultant-defined S5 evaluator."""

import itertools
import unittest

if __package__:
    from .relation_oracle import Curve, s3
    from .semaev_s5 import _s3_coefficients, s5
    from .toy_experiment import add, curve_points
else:
    from relation_oracle import Curve, s3
    from semaev_s5 import _s3_coefficients, s5
    from toy_experiment import add, curve_points


class SemaevS5Tests(unittest.TestCase):
    def test_s3_coefficient_expansion(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        for x, y, z in itertools.product(range(curve.p), repeat=3):
            coefficients = _s3_coefficients(x, y, curve)
            value = sum(c*pow(z, i, curve.p)
                        for i, c in enumerate(coefficients)) % curve.p
            self.assertEqual(value, s3(curve, x, y, z))

    def test_s5_zero_matches_every_rational_four_sum(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        points = curve_points(curve.p, curve.a, curve.b)
        xs = sorted({x for x, _ in points})
        canonical_y = {x: min(y for xx, y in points if xx == x) for x in xs}

        for leaves in itertools.product(xs, repeat=4):
            sums = set()
            for signs in itertools.product((1, -1), repeat=4):
                total = None
                for x, sign in zip(leaves, signs):
                    y = canonical_y[x]
                    point = (x, y if sign == 1 else -y % curve.p)
                    total = add(total, point, curve.p, curve.a)
                sums.add(total)

            for target_x in xs:
                expected = any(point is not None and point[0] == target_x
                               for point in sums)
                self.assertEqual(s5(curve, *leaves, target_x) == 0, expected,
                                 (leaves, target_x))


if __name__ == "__main__":
    unittest.main()
