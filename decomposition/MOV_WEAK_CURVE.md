# MOV reduction on a deliberately weak curve

This audit constructs an ECDLP instance whose subgroup is 256 bits but whose
embedding degree is two. It is a concrete weak curve family, not an attack on
secp256k1, P-256, or another standardized curve.

For `E: y^2 = x^3 + x` over `F_p`, where `p = 3 mod 4`, the curve is
supersingular and has `p + 1` points. Taking `p = 4r - 1` with prime `r`
therefore gives `#E(F_p) = 4r`. Multiplying a random point by four produces a
point in the prime-order-`r` subgroup. Since `p = -1 mod r`, the order of `p`
modulo `r` is two. The distortion map
`psi(x,y) = (-x, i*y)`, with `i^2 = -1`, places the pairing point in
`E(F_{p^2})`.

For a public ECDLP `Q = kP`, the reduced Tate pairing gives
`e_r(Q, psi(P)) = e_r(P, psi(P))^k`. Thus the scalar is transported to a
discrete logarithm in the order-`r` subgroup of `F_{p^2}^*`, following the
MOV reduction. The pairing implementation in `scripts/mov_attack.py` checks
that both pairing values are in the claimed subgroup; on the saved small demo
it also solves the finite-field logarithm and verifies the original curve
relation.

The generated large instance is in [data/mov_weak_curve_256.json](data/mov_weak_curve_256.json),
with its pairing output and parameter audit in
[data/mov_weak_curve_256.audit.json](data/mov_weak_curve_256.audit.json). It
uses a 256-bit subgroup and a 515-bit `F_{p^2}`. Evaluating the classical
high-characteristic NFS-DL expression
`L_q(1/3, (64/9)^(1/3) + o(1))` at this field size, while dropping the
unknown `o(1)` term, gives 64.07 bits. This is an asymptotic work-exponent
proxy, not a finite-size bound or a completed NFS logarithm. The code does not
solve the large finite-field DLP. NFS also has substantial precomputation and
individual-log stages; a 512-bit prime-field Logjam computation is historical
evidence of feasibility at a nearby field size, but is not a direct benchmark
for this quadratic extension.

The values `p` and `r` were checked with python-flint's probable-prime test;
the artifacts do not include primality certificates. The order formula and
embedding degree rely on both being prime. To generate a fresh instance and
run the MOV pairing reduction:

```sh
python scripts/mov_parameter_audit.py
python scripts/mov_attack.py data/mov_weak_curve_256.json
```

The second command reports `reduced_only` because baby-step giant-step is
intentionally capped; the finite-field NFS stage has not been run. The small,
fully solved control is saved in [data/mov_toy_demo.json](data/mov_toy_demo.json)
and [data/mov_toy_demo_result.json](data/mov_toy_demo_result.json), where the
recovered scalar is 17.

References: [Menezes, Okamoto, and Vanstone, “Reducing elliptic curve
logarithms to logarithms in a finite field”](https://doi.org/10.1109/18.259647);
[Schirokauer, “The Number Field Sieve and the Discrete Logarithm Problem”](https://library.slmath.org/books/Book44/files/12oliver.pdf);
[Joux, Odlyzko, and Pierrot, “The Past, Evolving Present, and Future of the
Discrete Logarithm”](https://www-users.cse.umn.edu/~odlyzko/doc/discretelogs2014.pdf);
[Adrian et al., “Imperfect Forward Secrecy: How Diffie-Hellman Fails in
Practice”](https://tlseminar.github.io/docs/logjam.pdf).
