#!/usr/bin/env python3
"""Audit the finite generic Cauchy-Hermite recursion for S3-tree networks.

H=ceil(s/floor(sqrt(ceil(log2 s)))) is the formal leaf threshold suggested
by the recursion. It is not a finite work bound unless the recursion's
packing conditions hold. The oracle budget uses balanced beta=1/(m+1).
"""

import json
import math
from pathlib import Path
import argparse

try:
    from .build_p256_binary_orbit_oracle import R
except ImportError:
    from build_p256_binary_orbit_oracle import R


FIELD_BITS = 256
POLLARD_LOG2 = 128


def audit_arity(arity):
    if arity < 4:
        raise ValueError("the rare-coverage balance needs arity at least four")
    # A binary S3 tree has arity leaves and arity-2 internal abscissae. Each
    # 256-bit variable is split into 256 equality vertices and two wires.
    edges = 4*(arity-1)*FIELD_BITS
    lam = math.ceil(math.log2(edges))
    leaf_divisor = math.isqrt(lam)
    leaf_cap = (edges+leaf_divisor-1)//leaf_divisor
    delta = math.ceil(edges**0.9)
    # In the cited finite recursion u_0 >= 2 forces a_0 >= 4. With r=17,
    # that gives D_arr >= r^(2*a_0) >= 17^8. The root packing condition is
    # M >= 2*D_arr^2*Delta, where M is the active root-call edge cap.
    minimum_d_arr = 17**8
    packing_rhs_lower = 2*minimum_d_arr**2*delta
    log_r = math.log2(R)
    relation_log = 2*log_r/(arity+1)
    oracle_budget_log = POLLARD_LOG2-relation_log
    return {
        "arity": arity,
        "network_edges": edges,
        "lambda_ceil_log2_edges": lam,
        "leaf_divisor_floor_sqrt_lambda": leaf_divisor,
        "formal_asymptotic_leaf_threshold_H": leaf_cap,
        "balanced_relation_and_linear_algebra_log2": relation_log,
        "max_oracle_log2_budget_to_beat_pollard": oracle_budget_log,
        "finite_recursion_audit": {
            "active_root_call_edge_cap_M": leaf_cap,
            "degree_limit_ceil_s_0_9": delta,
            "finite_theorem_requires_u_d_at_least": 2,
            "minimum_a0_if_u0_at_least_2": 4,
            "r": 17,
            "minimum_D_arr": minimum_d_arr,
            "condition_2_requires_M_at_least_2_D_arr_squared_Delta": packing_rhs_lower,
            "finite_recursion_conditions_possible_at_this_size": leaf_cap >= packing_rhs_lower,
            "generic_direct_sum_fallback_work_exponent": edges,
            "generic_fallback_exponent_minus_oracle_budget_bits": edges-oracle_budget_log,
            "interpretation": "the stated finite recursion is not instantiated at this size; direct summation is a generic fallback, not a lower bound on other solvers",
        },
        "interpretation": "The formal leaf threshold is not a finite P-256 work estimate here, and none of these generic bounds is a lower bound on alternative contraction engines.",
    }


def build_report():
    arities = list(range(4, 13))+[16, 32, 64]
    rows = [audit_arity(m) for m in arities]
    return {
        "status": "generic_backend_does_not_certify_p256_gate",
        "source": "OpenAI quantitative contraction theorem; Vandebroek 2026 finite-constant analysis",
        "source_urls": [
            "https://github.com/openai/math/blob/main/preprints/The-Exponential-Time-Hypothesis-is-False-October-25-2026/build/quantitative-contraction.tex",
            "https://www.alphaxiv.org/abs/2611.subexponential-sat-tensor-contraction",
        ],
        "scope": "S3-tree networks with 4*(m-1)*256 wires and balanced beta=1/(m+1)",
        "rows": rows,
        "minimum_formal_asymptotic_leaf_threshold_for_m_ge_4": rows[0]["formal_asymptotic_leaf_threshold_H"],
        "maximum_possible_oracle_budget_log2": POLLARD_LOG2,
        "claim_limit": "The comparison rejects this generic bound as a finite P-256 certificate; it does not rule out a structure-specific solver.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    encoded = json.dumps(build_report(), indent=2)+"\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()
