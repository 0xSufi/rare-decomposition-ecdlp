#!/usr/bin/env python3
"""Generate and audit a 256-bit ECDLP instance vulnerable to MOV.

The curve is E: y^2 = x^3 + x over F_p with p = 4r - 1 prime and r prime.
For p = 3 mod 4 this curve has p + 1 = 4r points, so its r-order subgroup
has embedding degree two. This is a deliberately weak domain, not a claim
about standardized curves.

The primality checks use python-flint's probable-prime predicate. The script
does not produce primality certificates or run a finite-field NFS solver.
"""

import argparse
import json
import math
import secrets
from pathlib import Path

from flint import fmpz

from mov_attack import emul, fpow, mov_reduce
from relation_oracle import square_root


def probable_prime(n):
    return bool(fmpz(n).is_prime())


def make_curve(order_bits, max_candidates):
    rng = secrets.SystemRandom()
    low, high = 1 << (order_bits - 1), 1 << order_bits
    for candidates in range(1, max_candidates + 1):
        r = rng.randrange(low, high) | 1
        if not probable_prime(r):
            continue
        p = 4 * r - 1
        if probable_prime(p):
            break
    else:
        raise RuntimeError(f"no pair found in {max_candidates} candidates")

    while True:
        x = rng.randrange(p)
        rhs = (x*x*x + x) % p
        y = square_root(rhs, p)
        if y is None:
            continue
        point = emul(4, (x, y), p)
        if point is not None and emul(r, point, p) is None:
            return p, r, point, candidates


def lq_classical_nfs_bits(field_size):
    """Evaluate log2 L_q(1/3,(64/9)^(1/3)), omitting the unknown o(1)."""
    c = (64 / 9) ** (1 / 3)
    log_q = math.log(field_size)
    exponent = c * log_q ** (1 / 3) * math.log(log_q) ** (2 / 3)
    return exponent / math.log(2)


def instance_data(p, r, generator, target):
    return {
        "curve": {
            "p": p,
            "a": 1,
            "b": 0,
            "order": r,
            "generator": list(generator),
        },
        "target": list(target),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order-bits", type=int, default=256)
    parser.add_argument("--max-candidates", type=int, default=1_000_000)
    parser.add_argument("--instance", type=Path, default=Path("data/mov_weak_curve_256.json"))
    parser.add_argument("--report", type=Path, default=Path("data/mov_weak_curve_256.audit.json"))
    args = parser.parse_args()
    if args.order_bits < 8:
        parser.error("--order-bits must be at least 8")

    p, r, generator, candidates = make_curve(args.order_bits, args.max_candidates)
    secret = secrets.randbelow(r - 1) + 1
    target = emul(secret, generator, p)
    if target is None:
        raise AssertionError("nonzero scalar produced the identity")

    instance = instance_data(p, r, generator, target)
    reduction = mov_reduce(instance, max_bsgs_entries=2_000_000)
    alpha = tuple(reduction["generator_pairing"])
    beta = tuple(reduction["target_pairing"])
    pairing_witness_check = fpow(alpha, secret, p) == beta
    curve_witness_check = emul(secret, generator, p) == target
    if not pairing_witness_check or not curve_witness_check:
        raise AssertionError("generated target failed the independent witness checks")

    field_size = p * p
    report = {
        "domain": "E: y^2 = x^3 + x over F_p, with #E(F_p)=p+1=4r",
        "embedding_degree": 2,
        "p_bits": p.bit_length(),
        "subgroup_order_bits": r.bit_length(),
        "pairing_field_bits": field_size.bit_length(),
        "probable_prime_checks": "python-flint fmpz.is_prime; no certificates included",
        "candidate_pairs_checked": candidates,
        "target_scalar_disclosed": False,
        "curve_relation_checked_during_generation": curve_witness_check,
        "pairing_relation_checked_during_generation": pairing_witness_check,
        "mov_reduction": reduction,
        "classical_nfs_heuristic": {
            "expression": "L_q(1/3, (64/9)^(1/3) + o(1)), q=p^2",
            "bits_with_o1_omitted": lq_classical_nfs_bits(field_size),
            "interpretation": "asymptotic work-exponent proxy only; not an NFS computation or a finite-size bound",
        },
        "scope": "deliberately weak custom curve; this does not apply to secp256k1 or P-256",
        "finite_field_dlog_solved": reduction["status"] == "recovered",
    }

    args.instance.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.instance.write_text(json.dumps(instance, indent=2) + "\n")
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "instance": str(args.instance),
        "report": str(args.report),
        "p_bits": p.bit_length(),
        "r_bits": r.bit_length(),
        "pairing_field_bits": field_size.bit_length(),
        "estimated_classical_nfs_bits_o1_omitted": report["classical_nfs_heuristic"]["bits_with_o1_omitted"],
        "mov_status": reduction["status"],
        "target_scalar_disclosed": False,
    }, indent=2))


if __name__ == "__main__":
    main()
