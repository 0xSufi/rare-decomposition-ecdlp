#!/usr/bin/env python3
"""Probable-prime testing and Pollard-rho factor discovery for tractable orders."""

import math

SMALL_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def is_probable_prime(value):
    if value < 2:
        return False
    for prime in SMALL_PRIMES:
        if value % prime == 0:
            return value == prime
    odd = value - 1
    shifts = 0
    while odd % 2 == 0:
        shifts += 1
        odd //= 2
    for base in SMALL_PRIMES:
        residue = pow(base, odd, value)
        if residue in (1, value - 1):
            continue
        for _ in range(shifts - 1):
            residue = residue * residue % value
            if residue == value - 1:
                break
        else:
            return False
    return True


def pollard_rho(value):
    if value % 2 == 0:
        return 2
    if value % 3 == 0:
        return 3
    for attempt in range(32):
        y = 2 + attempt
        c = 1 + 2 * attempt
        m = 128
        g, r, q = 1, 1, 1
        x = ys = 0
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % value
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % value
                    q = q * abs(x - y) % value
                g = math.gcd(q, value)
                k += m
            r *= 2
            if r > 1 << 32:
                break
        if g == value:
            while True:
                ys = (ys * ys + c) % value
                g = math.gcd(abs(x - ys), value)
                if g > 1:
                    break
            if g == value:
                continue
        if 1 < g < value:
            return g
    raise ValueError(f"Pollard-rho failed to factor {value}")


def montgomery_double(point, a24, modulus):
    x, z = point
    left = (x + z) ** 2 % modulus
    right = (x - z) ** 2 % modulus
    difference = (left - right) % modulus
    return (left * right % modulus,
            difference * (right + a24 * difference) % modulus)


def montgomery_add(first, second, difference, modulus):
    x1, z1 = first
    x2, z2 = second
    x0, z0 = difference
    left = (x1 + z1) * (x2 - z2) % modulus
    right = (x1 - z1) * (x2 + z2) % modulus
    return (z0 * (left + right) ** 2 % modulus,
            x0 * (left - right) ** 2 % modulus)


def montgomery_multiply(point, scalar, a24, modulus):
    if scalar == 0:
        return 0, 0
    if scalar == 1:
        return point
    r0 = point
    r1 = montgomery_double(point, a24, modulus)
    for bit in range(scalar.bit_length() - 2, -1, -1):
        if (scalar >> bit) & 1:
            r0 = montgomery_add(r0, r1, point, modulus)
            r1 = montgomery_double(r1, a24, modulus)
        else:
            r1 = montgomery_add(r0, r1, point, modulus)
            r0 = montgomery_double(r0, a24, modulus)
    return r0


def primes_through(bound):
    for value in range(2, bound + 1):
        for divisor in range(2, int(value ** 0.5) + 1):
            if value % divisor == 0:
                break
        else:
            yield value


def ecm_factor(value, bound=1000, attempts=32):
    if value % 2 == 0:
        return 2
    for attempt in range(attempts):
        a = 3 + attempt
        a24 = (a + 2) * pow(4, -1, value) % value
        point = (2 + attempt, 1)
        product = 1
        for index, prime in enumerate(primes_through(bound)):
            power = prime
            while power * prime <= bound:
                power *= prime
            point = montgomery_multiply(point, power, a24, value)
            product = product * point[1] % value
            if index % 32 == 31 or prime == bound:
                divisor = math.gcd(product, value)
                if 1 < divisor < value:
                    return divisor
                if divisor == value:
                    break
        divisor = math.gcd(product, value)
        if 1 < divisor < value:
            return divisor
    raise ValueError(f"stage-1 ECM failed to factor {value} at bound {bound}")


def _factor_recursive(value, factors):
    if value == 1:
        return
    if is_probable_prime(value):
        factors[value] = factors.get(value, 0) + 1
        return
    try:
        divisor = pollard_rho(value)
    except ValueError:
        divisor = ecm_factor(value)
    _factor_recursive(divisor, factors)
    _factor_recursive(value // divisor, factors)


def factor_dict(value):
    if value < 1:
        raise ValueError("factorization requires a positive integer")
    factors = {}
    remaining = value
    for prime in SMALL_PRIMES:
        while remaining % prime == 0:
            factors[prime] = factors.get(prime, 0) + 1
            remaining //= prime
    _factor_recursive(remaining, factors)
    return dict(sorted(factors.items()))


def prime_power_factors(value):
    return [prime ** exponent for prime, exponent in factor_dict(value).items()]
