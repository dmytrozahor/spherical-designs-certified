"""Independent sanity checks (floating point, not part of the proof)."""
import json, glob
import numpy as np
from numpy.polynomial.legendre import leggauss, legval
from core import stereo, eval_basis, from_xyz


def gram_check(t):
    # product rule exact for degree <= 2t: Gauss-Legendre in z x trapezoid in phi
    zq, wq = leggauss(t + 2)
    nphi = 2 * t + 2
    ph = 2 * np.pi * np.arange(nphi) / nphi
    Z, PH = np.meshgrid(zq, ph, indexing="ij")
    W = np.repeat(wq, nphi) / (2 * nphi)       # normalised measure, sums to 1
    R = np.sqrt(1 - Z ** 2)
    X = np.stack([(R * np.cos(PH)).ravel(), (R * np.sin(PH)).ravel(), Z.ravel()], 1)
    p = from_xyz(X)
    N = len(X)
    x, y, z = stereo(p[:N], p[N:], "float")
    B = np.array([b.v for b in eval_basis(x, y, z, t, "float")])
    G = (B * W) @ B.T
    D = np.diag(G)
    off = np.abs(G - np.diag(D)).max()
    means = np.abs(B @ W).max()     # each harmonic of degree >= 1 has mean 0
    return off, D.min(), D.max(), means


def legendre_check(rec):
    N = rec["free_points"]
    u = np.array([float.fromhex(a) for a in rec["stereographic_u_hex"]])
    v = np.array([float.fromhex(a) for a in rec["stereographic_v_hex"]])
    s = u * u + v * v
    X = np.stack([2 * u / (1 + s), 2 * v / (1 + s), (s - 1) / (1 + s)], 1)
    if rec["antipodal"]:
        X = np.vstack([X, -X])
    G = np.clip(X @ X.T, -1, 1)
    t = rec["t"]
    out = []
    for l in range(1, t + 2):
        c = np.zeros(l + 1); c[l] = 1
        out.append(abs(legval(G, c).sum()) / len(X) ** 2)
    return max(out[:t]), out[t]      # (should be ~0, should be clearly > 0)


if __name__ == "__main__":
    for t in (5, 10, 20, 30):
        print("gram", t, gram_check(t))
    for fn in sorted(glob.glob("certificates/t*.json")):
        rec = json.load(open(fn))
        a, b = legendre_check(rec)
        print(fn, rec["points_in_design"], f"max_l<=t {a:.1e}   l=t+1 {b:.1e}")
