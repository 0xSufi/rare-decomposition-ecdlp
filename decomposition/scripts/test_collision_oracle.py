"""Direct scalar information, walk invariants, and bounded failure behavior."""

import copy
import unittest
from unittest.mock import patch

from collision_oracle import AddingWalk, TaggedPoint, collision_certificate, solve_collision, tagged_batch
from relation_oracle import Arithmetic, Curve, CURVES, verify_certificate
from toy_experiment import add, mul


class CollisionTests(unittest.TestCase):
    def setUp(self):
        self.curve = Curve(13, 0, 2, 19, (1, 4))

    def test_every_scalar_and_multiple_walk_seeds(self):
        for secret in range(self.curve.order):
            target = mul(secret, self.curve.generator, self.curve.p, self.curve.a)
            for seed in (0, 73, 127):
                with patch('relation_oracle.bsgs', side_effect=AssertionError("hidden scalar solver")):
                    result = solve_collision(self.curve, target, seed=seed, max_steps=1000)
                self.assertEqual(result['status'], 'recovered')
                self.assertEqual(result['certificate']['scalar'], secret)
                self.assertNotEqual(result['certificate']['V'], 0)
                self.assertTrue(verify_certificate(self.curve, target, result['certificate']))

    def test_collision_terms_are_verified_and_tampering_rejected(self):
        curve, target = self.curve, mul(7, self.curve.generator, 13, 0)
        point = mul(18, curve.generator, 13, 0)
        cert = collision_certificate(19, TaggedPoint(point, 4, 2), TaggedPoint(point, 11, 1))
        self.assertEqual((cert['U'], cert['V'], cert['scalar']), (12, 1, 7))
        self.assertTrue(verify_certificate(curve, target, cert))
        for field in ('u', 'v', 'weight'):
            bad = copy.deepcopy(cert)
            bad['terms'][0][field] += 1
            with self.assertRaises(ValueError):
                verify_certificate(curve, target, bad)
        self.assertIsNone(collision_certificate(19, TaggedPoint(point, 4, 2), TaggedPoint(point, 4, 2)))
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            collision_certificate(19, TaggedPoint(point, 5, 2), TaggedPoint(point, 4, 2))
        with self.assertRaisesRegex(ValueError, 'collide'):
            collision_certificate(19, TaggedPoint(point, 4, 2), TaggedPoint(None, 0, 0))

    def test_shared_doubling_batch_matches_independent_multiplication(self):
        curve, target = self.curve, mul(7, self.curve.generator, 13, 0)
        arithmetic = Arithmetic(curve)
        tags = [(u, v) for u in range(-1, 20) for v in range(-1, 20)]
        for state, (u, v) in zip(tagged_batch(arithmetic, target, tags), tags):
            expected = add(mul(u % 19, curve.generator, 13, 0), mul(v % 19, target, 13, 0), 13, 0)
            self.assertEqual(state.point, expected)
            self.assertEqual((state.u, state.v), (u % 19, v % 19))
        self.assertEqual(tagged_batch(arithmetic, target, []), ())

    def test_walk_tags_track_full_points_and_partition_ignores_tags(self):
        curve, target = self.curve, mul(7, self.curve.generator, 13, 0)
        arithmetic = Arithmetic(curve)
        def state(u, v):
            return TaggedPoint(add(mul(u, curve.generator, 13, 0), mul(v, target, 13, 0), 13, 0), u, v)
        walk = AddingWalk(arithmetic, (state(1, 1), state(3, 2), state(7, 0)), b'test')
        first, second = state(4, 2), state(11, 1)
        self.assertEqual(first.point, second.point)
        self.assertEqual(walk.step(first).point, walk.step(second).point)
        current = state(0, 0)
        for _ in range(100):
            current = walk.step(current)
            self.assertEqual(current.point, state(current.u, current.v).point)

    def test_uninformative_cycle_restarts_then_can_recover(self):
        curve = CURVES[1]
        target = mul(137, curve.generator, curve.p, curve.a)
        original_step = AddingWalk.step
        calls = 0
        def first_cycle_is_degenerate(walk, state):
            nonlocal calls
            calls += 1
            return state if calls == 1 else original_step(walk, state)
        with patch.object(AddingWalk, 'step', first_cycle_is_degenerate):
            result = solve_collision(curve, target, seed=73)
        self.assertEqual(result['status'], 'recovered')
        self.assertGreaterEqual(result['zero_denominators'], 1)
        self.assertGreaterEqual(result['walks_started'], 2)
        self.assertEqual(result['certificate']['scalar'], 137)

    def test_exhausted_budgets_are_incomplete_not_absence(self):
        curve = CURVES[1]
        target = mul(137, curve.generator, curve.p, curve.a)
        result = solve_collision(curve, target, seed=73, max_steps=1)
        self.assertEqual((result['status'], result['reason']), ('incomplete', 'step_limit'))
        self.assertIsNone(result['certificate'])
        with patch.object(AddingWalk, 'step', lambda self, state: state):
            result = solve_collision(curve, target, seed=73, max_restarts=1)
        self.assertEqual((result['status'], result['reason']), ('incomplete', 'restart_limit'))
        self.assertEqual(result['zero_denominators'], 2)
        result = solve_collision(curve, target, timeout_seconds=1e-12)
        self.assertEqual((result['status'], result['reason']), ('incomplete', 'time_limit'))

    def test_invalid_inputs_and_subgroup_are_rejected(self):
        for kwargs in ({'partitions': 1}, {'max_steps': 0}, {'max_restarts': -1}, {'timeout_seconds': 0}):
            with self.assertRaises(ValueError):
                solve_collision(self.curve, self.curve.generator, **kwargs)
        with self.assertRaises(ValueError):
            solve_collision(self.curve, (0, 0))
        with self.assertRaises(ValueError):
            solve_collision(Curve(7, 1, 0, 2, (0, 0)), (1, 3))


if __name__ == '__main__':
    unittest.main()
