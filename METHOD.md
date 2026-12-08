# Method and results

## Reduction
X ⊂ S² is a t-design iff Σ_{x∈X} h(x) = 0 for every spherical harmonic h of degree 1..t. Basis used (`core.py`):
h_{l,m} = Q_l^m(z)·Re/Im (x+iy)^m, with Q_l^m = P_l^{(m)}/(2m−1)!! from the exact rational recurrence
(l−m+1) Q_{l+1} = (2l+1) z Q_l − (l+m) Q_{l−1}. On S² each h_{l,m} is a nonzero multiple of the real Y_{lm}; rows are scaled by exact powers of two.
For an antipodal set X ∪ (−X) and odd t, odd-degree harmonics cancel, so only even degrees 2..t−1 are imposed.

## Square system
Point i has stereographic coordinates (u_i, v_i): x = 2u/(1+s), y = 2v/(1+s), z = (s−1)/(1+s), s = u²+v². The system is rotation invariant, so 3–4 coordinates (pivoted QR on the Jacobian) are fixed at exact dyadic values. This leaves G(q) = 0 with as many unknowns as equations.

## Existence proof (Krawczyk test)
With centre q̃, box Q = q̃ ± r, and C ≈ G′(q̃)⁻¹: if
|C G(q̃)| + |I − C G′(Q)| r < r (componentwise),
then G has a unique zero in Q (Krawczyk; Rump, Acta Numerica 2010, Thm 13.1).
- q̃ is a dyadic rational, Newton-refined in 256-bit fixed point (residual ~10⁻³⁷); r = 2⁻⁷⁰.
- G(q̃) and the interval Jacobian G′(Q) are enclosed with interval arithmetic on Python integers (`bigiv.py`): sums are exact, products and quotients are rounded outward.
- Matrix products in floating point are bounded by |fl(AB) − AB| ≤ γₙ|A||B|, γₙ = nu/(1−nu) (Higham, *Accuracy and Stability*, §3), plus a 10⁻⁶ relative safety factor (`verify.py`).
- Distinctness: the stereographic map is 2-Lipschitz, so each exact point lies within 2√2·r of its centre. The minimal centre distance minus this displacement is > 0.087 in all cases.

Plain float64 intervals fail beyond t ≈ 24: interval evaluation overestimates errors in the three-term recurrence exponentially. This is why the enclosures use high-precision fixed point.

## Sanity checks (floating point, not part of the proof; `checks.py`)
- The basis Gram matrix under an exact product quadrature is diagonal to 10⁻¹⁴ (t ≤ 30), and every basis function has mean 0.
- For every design, Σᵢⱼ P_l(xᵢ·xⱼ)/N² ≤ 1.5·10⁻¹⁶ for l ≤ t, and ≥ 4.4·10⁻⁴ for l = t+1.

## Prior rigorous results (as far as known)
- N = (t+1)²: t ≤ 100 (Chen–Frommer–Lang 2011); t ≤ 160 (An–Chen 2016, arXiv:1611.02785).
- Hardin–Sloane (1996): algebraic proofs for small designs up to t = 9.
- t = 15, 19, 21 with 124, 198, 234 points (github.com/jblack874/32---Spherical-designs, 2026, unreviewed).

## Results
| t | N (certified) | (t+1)² (previous rigorous size) | type | box radius | Krawczyk radius | min distance ≥ | Hardin–Sloane smallest known |
|---|---|---|---|---|---|---|---|
| 2 | 6 | 9 | general | 8.5e-22 | 2.1e-31 | 1.1833 |  |
| 3 | 8 | 16 | antipodal | 8.5e-22 | 2.1e-31 | 1.1547 | 6 |
| 4 | 16 | 25 | general | 8.5e-22 | 7.9e-34 | 0.7393 | 14 |
| 5 | 20 | 36 | antipodal | 8.5e-22 | 5.2e-35 | 0.6488 | 12 |
| 6 | 26 | 49 | general | 8.5e-22 | 1.3e-32 | 0.5900 | 26 |
| 7 | 32 | 64 | antipodal | 8.5e-22 | 9.5e-34 | 0.5895 | 24 |
| 8 | 42 | 81 | general | 8.5e-22 | 1.4e-31 | 0.4680 | 36 |
| 9 | 48 | 100 | antipodal | 8.5e-22 | 2.2e-33 | 0.4366 | 48 |
| 10 | 62 | 121 | general | 8.5e-22 | 5.6e-31 | 0.3733 | 60 |
| 11 | 70 | 144 | antipodal | 8.5e-22 | 1.3e-32 | 0.3634 | 70 |
| 12 | 86 | 169 | general | 8.5e-22 | 1.4e-30 | 0.3262 | 84 |
| 13 | 94 | 196 | antipodal | 8.5e-22 | 2.0e-32 | 0.2946 | 94 |
| 14 | 114 | 225 | general | 8.5e-22 | 1.5e-30 | 0.2622 |  |
| 15 | 122 | 256 | antipodal | 8.5e-22 | 7.2e-32 | 0.2626 |  |
| 16 | 146 | 289 | general | 8.5e-22 | 7.5e-30 | 0.2470 |  |
| 17 | 156 | 324 | antipodal | 8.5e-22 | 2.5e-31 | 0.2276 |  |
| 18 | 182 | 361 | general | 8.5e-22 | 3.1e-29 | 0.2163 |  |
| 19 | 192 | 400 | antipodal | 8.5e-22 | 1.2e-31 | 0.2072 |  |
| 20 | 222 | 441 | general | 8.5e-22 | 5.1e-29 | 0.1956 |  |
| 21 | 234 | 484 | antipodal | 8.5e-22 | 4.6e-31 | 0.1886 |  |
| 22 | 266 | 529 | general | 8.5e-22 | 7.7e-29 | 0.1831 |  |
| 23 | 278 | 576 | antipodal | 8.5e-22 | 4.0e-31 | 0.1762 |  |
| 24 | 314 | 625 | general | 8.5e-22 | 5.1e-29 | 0.1599 |  |
| 25 | 328 | 676 | antipodal | 8.5e-22 | 6.1e-31 | 0.1581 |  |
| 26 | 366 | 729 | general | 8.5e-22 | 3.0e-28 | 0.1490 |  |
| 27 | 380 | 784 | antipodal | 8.5e-22 | 1.1e-30 | 0.1408 |  |
| 28 | 422 | 841 | general | 8.5e-22 | 2.4e-28 | 0.1464 |  |
| 29 | 438 | 900 | antipodal | 8.5e-22 | 1.7e-30 | 0.1408 |  |
| 30 | 482 | 961 | general | 8.5e-22 | 8.3e-28 | 0.1366 |  |
| 31 | 498 | 1024 | antipodal | 8.5e-22 | 5.3e-30 | 0.1242 |  |
| 32 | 546 | 1089 | general | 8.5e-22 | 7.0e-28 | 0.1241 |  |
| 33 | 564 | 1156 | antipodal | 8.5e-22 | 5.8e-30 | 0.1186 |  |
| 34 | 614 | 1225 | general | 8.5e-22 | 2.3e-27 | 0.1160 |  |
| 35 | 632 | 1296 | antipodal | 8.5e-22 | 1.7e-28 | 0.1124 |  |
| 36 | 686 | 1369 | general | 8.5e-22 | 2.7e-26 | 0.1088 |  |
| 37 | 706 | 1444 | antipodal | 8.5e-22 | 2.4e-28 | 0.1082 |  |
| 38 | 762 | 1521 | general | 8.5e-22 | 5.8e-25 | 0.0999 |  |
| 39 | 782 | 1600 | antipodal | 8.5e-22 | 1.3e-27 | 0.0979 |  |
| 40 | 842 | 1681 | general | 8.5e-22 | 3.9e-25 | 0.0976 |  |
| 41 | 864 | 1764 | antipodal | 8.5e-22 | 6.1e-27 | 0.0998 |  |
| 42 | 926 | 1849 | general | 8.5e-22 | 1.6e-24 | 0.0911 |  |
| 43 | 948 | 1936 | antipodal | 8.5e-22 | 4.7e-26 | 0.0931 |  |
| 44 | 1014 | 2025 | general | 8.5e-22 | 2.3e-23 | 0.0888 |  |
| 45 | 1038 | 2116 | antipodal | 8.5e-22 | 1.2e-25 | 0.0871 |  |

"Hardin–Sloane smallest known": smallest N in their table (t ≤ 13), mostly numerical.
