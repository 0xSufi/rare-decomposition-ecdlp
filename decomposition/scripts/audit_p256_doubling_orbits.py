#!/usr/bin/env python3
"""Verify that P-256 repeated-doubling images remain distinct up to sign."""

import json
from pathlib import Path


ORDER = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
LEVELS = 1 << 20


def audit(levels=LEVELS):
    residue = 1
    seen = {}
    first_collision = None
    for level in range(levels):
        orbit_representative = min(residue, ORDER-residue)
        previous = seen.get(orbit_representative)
        if previous is not None:
            first_collision = {
                "level": level,
                "previous_level": previous,
                "scalar_residue": residue,
                "orbit_representative": orbit_representative,
            }
            break
        seen[orbit_representative] = level
        residue = (2*residue) % ORDER
    return {
        "group_order_hex": f"0x{ORDER:064x}",
        "levels_checked": levels,
        "unique_x_orbits_up_to_sign": len(seen),
        "first_collision": first_collision,
        "verified_unique": first_collision is None,
        "criterion": (
            "For a nonidentity point in a prime-order group, x([a]A)=x([b]A) "
            "iff a = +/-b modulo the group order. The scan checks this exact "
            "scalar condition for every 0 <= j < levels."
        ),
    }


def main():
    report = audit()
    output = Path("data/p256_doubling_orbits.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
