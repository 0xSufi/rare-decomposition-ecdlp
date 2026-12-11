#!/usr/bin/env python3
"""Direct, bounded-memory relation discovery with an adding walk and Brent cycles.

Every state is X=uG+vQ. A collision of distinct tags gives UG+VQ=O;
only V != 0 is accepted. This is a generic square-root baseline, not a
sub-square-root coordinate attack. No scalar solver or visited-point table
is used. The reference affine arithmetic is intended for research instances.
"""

from dataclasses import dataclass
import hashlib
import random
import time

if __package__:
    from .relation_oracle import Arithmetic, verify_certificate
else:
    from relation_oracle import Arithmetic, verify_certificate


@dataclass(frozen=True)
class TaggedPoint:
    point: object
    u: int
    v: int


def tagged_batch(arithmetic, target, tags):
    """Share successive doublings across a batch, retaining no power table.

For s tags and b scalar bits this uses at most 2(b-1) doublings and
2sb additions, with s accumulators and two rolling power points.
"""
    order = arithmetic.curve.order
    tags = tuple((u % order, v % order) for u, v in tags)
    if not tags:
        return ()
    points = [None]*len(tags)
    generator_power, target_power = arithmetic.curve.generator, target
    bits = max(max(u, v).bit_length() for u, v in tags)
    for bit in range(bits):
        for i, (u, v) in enumerate(tags):
            if u >> bit & 1:
                points[i] = arithmetic.add(points[i], generator_power)
            if v >> bit & 1:
                points[i] = arithmetic.add(points[i], target_power)
        if bit+1 < bits:
            generator_power = arithmetic.add(generator_power, generator_power)
            target_power = arithmetic.add(target_power, target_power)
    return tuple(TaggedPoint(point, u, v) for point, (u, v) in zip(points, tags))


def collision_certificate(order, left, right):
    """Retain both original representations; do not divide by a zero tag."""
    if left.point != right.point:
        raise ValueError("points do not collide")
    U, V = (left.u-right.u) % order, (left.v-right.v) % order
    if V == 0:
        if U != 0:
            raise ValueError("inconsistent collision tags")
        return None
    return {"columns": [left.point], "U": U, "V": V,
            "scalar": -U*pow(V, -1, order) % order,
            "terms": [{"weight": 1, "u": left.u, "v": left.v, "row": [(0, 1)]},
                      {"weight": order-1, "u": right.u, "v": right.v, "row": [(0, 1)]}]}


class AddingWalk:
    """Point-only partition: equal points always take the same next jump."""
    def __init__(self, arithmetic, jumps, salt):
        if not jumps or any(jump.point is None for jump in jumps):
            raise ValueError("nonidentity jumps required")
        self.arithmetic, self.jumps, self.salt = arithmetic, tuple(jumps), salt
        self.coordinate_bytes = (arithmetic.curve.p.bit_length()+7)//8

    def partition(self, point):
        encoded = (b"\x00" if point is None else
                   bytes((2+(point[1] & 1),))+point[0].to_bytes(self.coordinate_bytes, "big"))
        digest = hashlib.blake2b(encoded, key=self.salt, digest_size=8).digest()
        return int.from_bytes(digest, "big") % len(self.jumps)

    def step(self, state):
        self.arithmetic.tick("partition_hashes")
        jump = self.jumps[self.partition(state.point)]
        order = self.arithmetic.curve.order
        return TaggedPoint(self.arithmetic.add(state.point, jump.point),
                           (state.u+jump.u) % order, (state.v+jump.v) % order)


def solve_collision(curve, target, seed=73, partitions=16, max_steps=1000000,
                    max_restarts=32, timeout_seconds=None):
    if partitions < 2 or max_steps < 1 or max_restarts < 0:
        raise ValueError("need at least two partitions, positive steps, and nonnegative restarts")
    if timeout_seconds is not None and timeout_seconds <= 0:
        raise ValueError("timeout must be positive")
    start = time.perf_counter()
    arithmetic = Arithmetic(curve)
    with arithmetic.phase("input_validation"):
        curve.validate(arithmetic)
        if not curve.contains(target) or arithmetic.mul(curve.order, target) is not None:
            raise ValueError("invalid public target")
    rng = random.Random(seed)
    report = {"status": "incomplete", "reason": "", "certificate": None,
              "seed": seed, "partitions": partitions, "max_steps": max_steps,
              "max_restarts": max_restarts, "timeout_seconds": timeout_seconds,
              "walk_steps": 0, "walks_started": 0, "zero_denominators": 0,
              "setup_draws": 0, "search_state_point_records": 0,
              "information_rank_gain": 0, "recovery_source": None}

    def finish(certificate=None, source=None, reason=""):
        if certificate is not None:
            verify_certificate(curve, target, certificate, arithmetic)
            report.update(status="recovered", certificate=certificate,
                          information_rank_gain=1, recovery_source=source)
        report.update(reason=reason, seconds=time.perf_counter()-start,
                      group_additions=arithmetic.total_group_additions(), counts=dict(arithmetic.counts))
        return report

    def expired():
        return timeout_seconds is not None and time.perf_counter()-start >= timeout_seconds

    def random_state():
        u, v = rng.randrange(curve.order), rng.randrange(curve.order)
        report["setup_draws"] += 1
        point = arithmetic.add(arithmetic.mul(u, curve.generator), arithmetic.mul(v, target))
        return TaggedPoint(point, u, v)

    def identity_relation(state):
        if state.point is not None:
            return None
        return collision_certificate(curve.order, state, TaggedPoint(None, 0, 0))

    if target is None:
        return finish(identity_relation(TaggedPoint(None, 0, 1)), "identity_target")

    for attempt in range(max_restarts+1):
        if expired():
            return finish(reason="time_limit")
        report["walks_started"] += 1
        # Discard all previous jump/state references before allocating a restart.
        walk, checkpoint, state = None, None, None
        jumps = []
        with arithmetic.phase("walk_setup"):
            # Bound rejection work even for very small groups or a poor seed.
            remaining_draws = 32*partitions
            while len(jumps) < partitions and remaining_draws:
                if expired():
                    return finish(reason="time_limit")
                count = min(partitions-len(jumps), remaining_draws)
                tags = [(rng.randrange(curve.order), rng.randrange(curve.order)) for _ in range(count)]
                report["setup_draws"] += count
                remaining_draws -= count
                report["search_state_point_records"] = max(report["search_state_point_records"], len(jumps)+count+2)
                batch = tagged_batch(arithmetic, target, tags)
                for jump in batch:
                    if jump.point is None:
                        certificate = identity_relation(jump)
                        if certificate is not None:
                            return finish(certificate, "setup_identity")
                    else:
                        jumps.append(jump)
                batch = None
            if len(jumps) < partitions:
                return finish(reason="setup_draw_limit")
            state = random_state()
        certificate = identity_relation(state)
        if certificate is not None:
            return finish(certificate, "setup_identity")
        walk = AddingWalk(arithmetic, jumps, rng.getrandbits(128).to_bytes(16, "big"))
        checkpoint, power, distance = state, 1, 0
        report["search_state_point_records"] = max(report["search_state_point_records"], len(jumps)+2)
        with arithmetic.phase("walk"):
            while report["walk_steps"] < max_steps:
                if expired():
                    return finish(reason="time_limit")
                state = walk.step(state)
                report["walk_steps"] += 1
                distance += 1
                if state.point == checkpoint.point:
                    certificate = collision_certificate(curve.order, checkpoint, state)
                    if certificate is not None:
                        return finish(certificate, "walk_collision")
                    report["zero_denominators"] += 1
                    break
                if distance == power:
                    checkpoint, power, distance = state, 2*power, 0
            else:
                return finish(reason="step_limit")
        if report["walk_steps"] >= max_steps:
            return finish(reason="step_limit")
    return finish(reason="restart_limit")


def main():
    import argparse
    from dataclasses import asdict
    import json
    from pathlib import Path
    if __package__:
        from .relation_oracle import read_instance
    else:
        from relation_oracle import read_instance
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance", type=Path)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--partitions", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=1000000)
    parser.add_argument("--max-restarts", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    curve, target = read_instance(json.loads(args.instance.read_text()))
    report = solve_collision(curve, target, args.seed, args.partitions,
                             args.max_steps, args.max_restarts, args.seconds)
    report.update(curve=asdict(curve), target=target)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    if report["status"] == "recovered":
        print(f"verified k={report['certificate']['scalar']}; {report['walk_steps']} walk steps; "
              f"{report['group_additions']} total group calls; {report['seconds']:.3f}s")
        return 0
    print(f"incomplete: {report['reason']}; {report['walk_steps']} walk steps; {report['seconds']:.3f}s")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
