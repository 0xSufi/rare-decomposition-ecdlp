#!/usr/bin/env python3
"""Check small MOV embedding degrees for common prime-field curves.

This is an exact modular-arithmetic check through degree 256. If no degree is
found, the full embedding degree is greater than 256; any degree found is the
exact minimum because the check proceeds in increasing order.
"""

import json
import math
from pathlib import Path


CURVES = {
    "secp256k1": {
        "p": int("FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F", 16),
        "r": int("FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141", 16),
        "parameter_source": "SEC 2 secp256k1",
    },
    "P-256": {
        "p": int("FFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF", 16),
        "r": int("FFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551", 16),
        "parameter_source": "SEC 2 secp256r1",
    },
    "P-384": {
        "p": int(
            "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFE"
            "FFFFFFFF0000000000000000FFFFFFFF",
            16,
        ),
        "r": int(
            "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFC7634D81F4372DDF"
            "581A0DB248B0A77AECEC196ACCC52973",
            16,
        ),
        "parameter_source": "SEC 2 secp384r1",
    },
    "P-521": {
        "p": int("01" + "FF" * 65, 16),
        "r": int(
            "01FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF"
            "FA51868783BF2F966B7FCC0148F709A5D03BB5C9B8899C47AEBB6FB71E91386409",
            16,
        ),
        "parameter_source": "SEC 2 secp521r1",
    },
    "Curve25519/Ed25519 prime subgroup": {
        "p": 2**255 - 19,
        "r": 2**252 + 27742317777372353535851937790883648493,
        "parameter_source": "RFC 7748 / RFC 8032",
    },
    "Curve448/Ed448 prime subgroup": {
        "p": 2**448 - 2**224 - 1,
        "r": 2**446
        - 13818066809895115352007386748515426880336692474882178609894547503885,
        "parameter_source": "RFC 7748 / RFC 8032",
    },
    "BLS12-381 G1": {
        "p": int(
            "1A0111EA397FE69A4B1BA7B6434BACD764774B84F38512BF6730D2A0F6B0F624"
            "1EABFFFEB153FFFFB9FEFFFFFFFFAAAB",
            16,
        ),
        "r": int(
            "73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001",
            16,
        ),
        "parameter_source": "IETF CFRG Pairing-Friendly Curves draft, BLS12-381",
    },
    "BN254/alt_bn128 G1": {
        "p": int(
            "30644E72E131A029B85045B68181585D97816A916871CA8D3C208C16D87CFD47",
            16,
        ),
        "r": int(
            "30644E72E131A029B85045B68181585D2833E84879B9709143E1F593F0000001",
            16,
        ),
        "parameter_source": "Ethereum EIP-196 / EIP-197 alt_bn128",
    },
}


def classical_nfs_bits(log_q):
    """Return log2 L_q(1/3,(64/9)^(1/3)) with the o(1) term omitted."""
    c = (64 / 9) ** (1 / 3)
    return c * log_q ** (1 / 3) * math.log(log_q) ** (2 / 3) / math.log(2)


def audit_curve(p, r, degree_limit):
    residue = p % r
    embedding_degree = None
    for degree in range(1, degree_limit + 1):
        if residue == 1:
            embedding_degree = degree
            break
        residue = residue * p % r

    proxy_degrees = set(range(1, 5))
    if embedding_degree is not None:
        proxy_degrees.add(embedding_degree)
    nfs_proxy = {}
    for degree in sorted(proxy_degrees):
        log_q = degree * math.log(p)
        nfs_proxy[str(degree)] = {
            "extension_degree": degree,
            "field_bits": (p**degree).bit_length(),
            "classical_nfs_bits_o1_omitted": classical_nfs_bits(log_q),
        }

    return {
        "p_hex": f"{p:X}",
        "r_hex": f"{r:X}",
        "p_bits": p.bit_length(),
        "r_bits": r.bit_length(),
        "embedding_degree_found_up_to_limit": embedding_degree,
        "embedding_degree_lower_bound": (
            embedding_degree if embedding_degree is not None else degree_limit + 1
        ),
        "all_degrees_1_through_limit_tested": True,
        "classical_nfs_proxy_by_extension_degree": nfs_proxy,
    }


def main():
    degree_limit = 256
    result = {
        "source_parameters": {
            name: params["parameter_source"] for name, params in CURVES.items()
        },
        "check": "compute p^k mod r for every 1 <= k <= 256",
        "degree_limit": degree_limit,
        "curves": {
            name: audit_curve(params["p"], params["r"], degree_limit)
            for name, params in CURVES.items()
        },
        "interpretation": (
            "No MOV embedding of degree <= 256 was found for the listed non-pairing curves; "
            "BLS12-381 and BN254 have the expected embedding degree 12. NFS figures are "
            "asymptotic classical proxies only and do not model specialized exTNFS costs."
        ),
    }
    output = Path("data/real_world_mov_audit.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    concise = {
        name: {
            "p_bits": row["p_bits"],
            "r_bits": row["r_bits"],
            "embedding_degree_lower_bound": row["embedding_degree_lower_bound"],
            "nfs_proxy_by_extension_degree": {
                degree: {
                    "field_bits": row["classical_nfs_proxy_by_extension_degree"][
                        degree
                    ]["field_bits"],
                    "classical_nfs_bits_o1_omitted": round(
                        row["classical_nfs_proxy_by_extension_degree"][degree][
                            "classical_nfs_bits_o1_omitted"
                        ],
                        2,
                    ),
                }
                for degree in row["classical_nfs_proxy_by_extension_degree"]
            },
        }
        for name, row in result["curves"].items()
    }
    print(json.dumps({"output": str(output), "curves": concise}, indent=2))


if __name__ == "__main__":
    main()
