#!/usr/bin/env python3
"""Compare native CSR and Python scheduler intake outcomes."""

from check_mp_engine import CANDIDATES
from check_scheduler_mp_solve import run_scheduler
from mp_engine import MP_PRIMES


def main():
    import sys
    library = sys.argv[1] if len(sys.argv) > 1 else "build/libdlp_collect_mp.so"
    baseline = run_scheduler(library, 2311, 3, 1142, 796, 2310,
                             (2, 3, 5, 7, 11), 4096, 256)
    native = run_scheduler(library, 2311, 3, 1142, 796, 2310,
                           (2, 3, 5, 7, 11), 4096, 256, extra_args=("--native-csr",))
    if (baseline["status"] != native["status"] or baseline["scalar"] != native["scalar"] or
            not native["match"] or native["false_relations"]):
        raise SystemExit(f"native scheduler changed the small solve: {native}")
    print(f"native CSR recovered scalar {native['scalar']} with zero false relations; "
          f"seconds default={baseline['total_seconds']:.6f} native={native['total_seconds']:.6f}")

    p, full_generator = MP_PRIMES[128]
    q = (p - 1) // 2
    generator = pow(full_generator, 2, p)
    target = pow(generator, 796, p)
    baseline = run_scheduler(library, p, generator, target, 796, q, (q,),
                             CANDIDATES, 25 + CANDIDATES)
    native = run_scheduler(library, p, generator, target, 796, q, (q,),
                           CANDIDATES, 25 + CANDIDATES, extra_args=("--native-csr",))
    if (native["status"] != "underdetermined" or native["scalar"] is not None or
            native["false_relations"] or native["projection"] != baseline["projection"]):
        raise SystemExit(f"native scheduler changed high-field rank behavior: {native}")
    print("native CSR preserves 128-bit rank and underdetermined behavior")

    wide = run_scheduler(library, 1000003, 446713, 1, 796, 1000002, (),
                         1, 256, extra_args=("--native-csr", "--collect-only"))
    if wide["verified_relations"] != 1 or wide["false_relations"]:
        raise SystemExit(f"native wide-factor intake failed: {wide}")
    print("native CSR wide-factor intake verified one relation with zero false rows")
    print("native scheduler checks passed")


if __name__ == "__main__":
    main()
