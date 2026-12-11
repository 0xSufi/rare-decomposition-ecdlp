#!/usr/bin/env python3
"""Generic DLP baselines: Pollard rho and baby-step giant-step."""

import math
import time


def bsgs(p, g, h):
    started = time.perf_counter()
    order = p - 1
    width = math.isqrt(order) + 1
    baby = {}
    value = 1
    steps = 0
    for j in range(width):
        steps += 1
        baby.setdefault(value, j)
        value = value * g % p
    factor = pow(g, order - width, p)
    current = h
    for i in range(width):
        steps += 1
        if current in baby:
            scalar = (i * width + baby[current]) % order
            verified = pow(g, scalar, p) == h
            return {"scalar": scalar if verified else None, "steps": steps,
                    "seconds": time.perf_counter() - started, "verified": verified}
        current = current * factor % p
    return {"scalar": None, "steps": steps,
            "seconds": time.perf_counter() - started, "verified": False}


def pollard_rho(p, g, h, seed=1, max_steps=None):
    started = time.perf_counter()
    order = p - 1
    if max_steps is None:
        max_steps = int(math.isqrt(order) * 8) + 100
    state = seed & ((1 << 64) - 1)

    def random_bounded(limit):
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return state % limit

    jumps = [(random_bounded(order), random_bounded(order)) for _ in range(16)]
    a = random_bounded(order)
    b = random_bounded(order)
    x = pow(g, a, p) * pow(h, b, p) % p
    tau_a, tau_b, tau_x = a, b, x
    steps = 0

    def advance(aa, bb, xx):
        kind = xx % len(jumps)
        alpha, beta = jumps[kind]
        return ((aa + alpha) % order, (bb + beta) % order,
                xx * pow(g, alpha, p) % p * pow(h, beta, p) % p)

    while steps < max_steps:
        a, b, x = advance(a, b, x)
        tau_a, tau_b, tau_x = advance(tau_a, tau_b, tau_x)
        tau_a, tau_b, tau_x = advance(tau_a, tau_b, tau_x)
        steps += 1
        if x == tau_x:
            denominator = (tau_b - b) % order
            numerator = (a - tau_a) % order
            if denominator and math.gcd(denominator, order) == 1:
                scalar = (numerator * pow(denominator, -1, order)) % order
                if pow(g, scalar, p) == h:
                    return {"scalar": scalar, "steps": steps,
                            "seconds": time.perf_counter() - started, "verified": True}
            if denominator:
                common = math.gcd(denominator, order)
                if numerator % common == 0:
                    reduced = order // common
                    coefficient = (denominator // common) % reduced
                    rhs = (numerator // common) % reduced
                    if coefficient and math.gcd(coefficient, reduced) == 1:
                        base = (rhs * pow(coefficient, -1, reduced)) % reduced
                        for offset in range(common):
                            scalar = (base + offset * reduced) % order
                            if pow(g, scalar, p) == h:
                                return {"scalar": scalar, "steps": steps,
                                        "seconds": time.perf_counter() - started,
                                        "verified": True}
            a, b = random_bounded(order), random_bounded(order)
            x = pow(g, a, p) * pow(h, b, p) % p
            tau_a, tau_b, tau_x = a, b, x
    return {"scalar": None, "steps": steps,
            "seconds": time.perf_counter() - started, "verified": False}
