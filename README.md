# Certified spherical t-designs on S² with ≈ t²/2 points (2 ≤ t ≤ 45)

## Problem
A **spherical t-design** is a finite set X ⊂ S² such that the average of every polynomial of degree ≤ t over X equals its average over the sphere. A key question is how few points are needed. Hardin and Sloane conjectured that about t²/2 points suffice. Womersley computed such "efficient" designs numerically up to t = 180. However, rigorous existence proofs were only known for **(t+1)² points** (Chen–Frommer–Lang 2011, t ≤ 100; later t ≤ 160) and for a few small or isolated cases.

## Result
For every 2 ≤ t ≤ 45 there exists a spherical t-design on S² with

| t | N |
|---|---|
| even (t ≠ 4) | ⌈(t+1)²/2⌉ + 1 |
| odd (t ∉ {5, 7, 11}), antipodal | 2⌈(t²+t+4)/4⌉ |
| 4, 5, 7, 11 | 16, 20, 32, 70 |

This is roughly half the previously certified size (t+1)². Some cases match the smallest sizes Hardin–Sloane found numerically: t = 6 (26 points), t = 11 (70), t = 13 (94). Full table: [METHOD.md](METHOD.md).

## Solution
A computer-assisted proof:
1. t-design ⇔ the sum over X of each spherical harmonic of degree 1..t vanishes (for antipodal sets only even degrees remain).
2. Points are parametrised stereographically, so all quantities are rational functions. Fixing 3–4 coordinates removes the rotation symmetry and leaves a square nonlinear system.
3. A numerical solution is refined to ~10⁻³⁷ in 256-bit fixed point.
4. The **Krawczyk interval test** on a box of radius 2⁻⁷⁰ proves that an exact solution exists in the box. All enclosures use exact big-integer interval arithmetic with outward rounding. The points are also certified to be distinct.

## Verify
Requires Python ≥ 3.10, numpy, scipy.
```
pip install -r requirements.txt
python3 check_certificates.py          # re-checks all 44 certificates from stored data
python3 check_certificates.py 19 30    # selected t
python3 compute.py 20                  # recompute + certify from scratch
```
Each `certificates/tXXX.json` stores the exact centre (numerators over 2²⁵⁶), the fixed coordinates, the box radius and the Krawczyk bounds.

## Status
Computer-assisted, single implementation, not peer reviewed, no formal proof. Independent re-implementations and reviews are welcome.

## References
- X. Chen, A. Frommer, B. Lang, *Computational existence proofs for spherical t-designs*, Numer. Math. 117 (2011).
- R. S. Womersley, *Efficient spherical designs with good geometric properties* (2018), arXiv:1709.01624.
- R. H. Hardin, N. J. A. Sloane, *McLaren's improved snub cube and other new spherical designs in three dimensions*, DCG 15 (1996).
- A. Bondarenko, D. Radchenko, M. Viazovska, *Optimal asymptotic bounds for spherical designs*, Ann. Math. 178 (2013).
- S. M. Rump, *Verification methods: rigorous results using floating-point arithmetic*, Acta Numerica 19 (2010).

*Developed with AI assistance (Claude).*
