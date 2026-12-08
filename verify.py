"""Rigorous (computer-assisted) existence proof of a spherical t-design near a
numerical approximation, via the Krawczyk operator.

Setting.  Unknowns p = (u_1..u_N, v_1..v_N) (stereographic).  g(p) = (sum_i h_k(x_i))_k
over the basis rows k used (all harmonics of degree 1..t, or only even degrees in
the antipodal case).  Because of rotation invariance the Jacobian is rank-deficient,
so 'spare' coordinates are fixed at exact floating-point values; the remaining
square system G(q) = 0 (q = free coordinates) is verified.

Krawczyk test.  Box Q = [q~ - r, q~ + r], C ~ inverse of Jacobian at q~,
    K = q~ - C G(q~) + (I - C G'(Q)) (Q - q~).
If K ⊂ int Q then G has exactly one zero in Q (Krawczyk 1969, Moore 1977,
Rump 2010 Acta Numerica Thm 13.1).  Sufficient:
    |C G(q~)| + |I - C G'(Q)| r  <  r   (componentwise),
which is what we check with rigorous upper bounds.

Floating-point rigour.  Function values / Jacobian entries are enclosed with
outward-rounded interval arithmetic (core.Iv).  Sums and matrix products are
done in floating point with the a-priori bound |fl(sum) - sum| <= gamma_n sum|.|,
gamma_n = n u/(1 - n u), u = 2^-53 (Higham, Accuracy and Stability, Thm 3.1/3.5),
valid for any summation order; a relative safety factor 1+1e-6 and an absolute
term for underflow are added on top.
"""
import json
import numpy as np
from scipy.linalg import qr
from bigiv import BIv, to_float_down, to_float_up
from core import Iv, dn, up, stereo, eval_basis, row_mask, residual_and_jac_sym, to_xyz

U = 2.0 ** -53
SAFE = 1 + 1e-6
TINY = 1e-290


def gamma(n):
    return (n + 2) * U / (1 - (n + 2) * U)


def rsum_bounds(a, axis):
    """Lower/upper bounds for the exact sum of float array a along axis."""
    n = a.shape[axis]
    s = np.sum(a, axis=axis)
    g = gamma(n)
    e = up(g / (1 - g) * SAFE * np.sum(np.abs(a), axis=axis) + TINY * n)
    return dn(s - e), up(s + e)


def mm(A, B):
    """P = fl(A@B) and E >= |A@B - P| rigorously."""
    n = A.shape[1]
    P = A @ B
    S = np.abs(A) @ np.abs(B)
    g = gamma(n)
    E = up(g / (1 - g) * SAFE * S + TINY * n)
    return P, E


def ub_nonneg(A, B):
    """Upper bound for A@B with A, B >= 0 (floats)."""
    n = A.shape[1]
    g = gamma(n)
    return up((A @ B) / (1 - g) * SAFE + TINY * n)


def iv_rows(p_c, r_vec, t, sym, big=False):
    """Interval evaluation over the box p_c ± r_vec. Returns (vals, du, dv) as
    lists of Iv over points, restricted to the used rows."""
    N = p_c.size // 2
    uc, vc = p_c[:N], p_c[N:]
    ur, vr = r_vec[:N], r_vec[N:]
    cls = BIv if big else Iv
    if big:
        u = BIv.from_float_bounds(dn(uc - ur) if np.any(ur) else uc, up(uc + ur) if np.any(ur) else uc)
        v = BIv.from_float_bounds(dn(vc - vr) if np.any(vr) else vc, up(vc + vr) if np.any(vr) else vc)
    else:
        u = Iv(dn(uc - ur), up(uc + ur))
        v = Iv(dn(vc - vr), up(vc + vr))
    x, y, z = stereo(u, v, "iv", cls)
    B = eval_basis(x, y, z, t, "iv", cls)
    mk = row_mask(t, sym)
    return [b for b, k in zip(B, mk) if k]


def choose_fixed(p, t, sym):
    F, J = residual_and_jac_sym(p, t, sym)
    m, n = J.shape
    _, _, piv = qr(J, pivoting=True, mode="economic")
    free = np.sort(piv[:m])
    fixed = np.sort(piv[m:])
    return free, fixed


def newton_square(p, free, t, sym, iters=20):
    for _ in range(iters):
        F, J = residual_and_jac_sym(p, t, sym)
        if np.max(np.abs(F)) < 1e-16:
            break
        dq = np.linalg.solve(J[:, free], -F)
        p = p.copy()
        p[free] += dq
    F, _ = residual_and_jac_sym(p, t, sym)
    return p, np.max(np.abs(F))


def krawczyk(p, free, t, sym, r0, big_jac=False, Gcache=None):
    n = p.size
    m = free.size
    # --- G(q~): point evaluation
    if Gcache is not None and "G" in Gcache:
        flo, fhi = Gcache["G"]
    else:
        # exact fixed-point interval evaluation; sums over points are exact
        rows = iv_rows(p, np.zeros(n), t, sym, big=True)
        flo = to_float_down(np.array([b.v.lo.sum() for b in rows], dtype=object))
        fhi = to_float_up(np.array([b.v.hi.sum() for b in rows], dtype=object))
        if Gcache is not None:
            Gcache["G"] = (flo, fhi)
    # --- G'(Q): interval Jacobian over the box (free coords ± r0)
    rv = np.zeros(n)
    rv[free] = r0
    rows_b = iv_rows(p, rv, t, sym, big=big_jac)
    N = n // 2
    Jlo = np.empty((m, m))
    Jhi = np.empty((m, m))
    for k, b in enumerate(rows_b):
        if big_jac:
            lo = to_float_down(np.concatenate([b.du.lo, b.dv.lo]))
            hi = to_float_up(np.concatenate([b.du.hi, b.dv.hi]))
        else:
            lo = np.concatenate([b.du.lo, b.dv.lo])
            hi = np.concatenate([b.du.hi, b.dv.hi])
        Jlo[k] = lo[free]
        Jhi[k] = hi[free]
    assert np.all(Jlo <= Jhi)
    Jc = 0.5 * (Jlo + Jhi)
    Jr = np.maximum(up(Jhi - Jc), up(Jc - Jlo))
    fc = 0.5 * (flo + fhi)
    fr = np.maximum(up(fhi - fc), up(fc - flo))
    C = np.linalg.inv(Jc)
    absC = np.abs(C)
    # |I - C J(Q)| <= |I - fl(C Jc)| + E + |C| Jr
    P1, E1 = mm(C, Jc)
    D = np.eye(m) - P1
    Mup = up(np.abs(D) * SAFE + E1 + ub_nonneg(absC, Jr))
    # |C G(q~)| <= |fl(C fc)| + E + |C| fr
    P2, E2 = mm(C, fc[:, None])
    cf = up(np.abs(P2[:, 0]) * SAFE + E2[:, 0] + ub_nonneg(absC, fr[:, None])[:, 0])
    rvec = np.full(m, r0)
    Mr = ub_nonneg(Mup, rvec[:, None])[:, 0]
    rK = up((cf + Mr) * SAFE)
    ok = bool(np.all(rK < rvec))
    return ok, dict(r=r0, rK_max=float(rK.max()), CG_max=float(cf.max()),
                    Mnorm_inf=float(Mup.sum(1).max()), Gwidth=float(fr.max()),
                    cond_est=float(np.linalg.cond(Jc)))


def min_dist(p, sym, r0):
    X = to_xyz(p)
    if sym:
        X = np.vstack([X, -X])
    G = X @ X.T
    d2 = np.maximum(2 - 2 * G, 0)
    np.fill_diagonal(d2, np.inf)
    dmin = float(np.sqrt(d2.min()))
    # stereographic map is 2/(1+s)-Lipschitz <= 2 per coordinate pair:
    # each exact point within 2*sqrt(2)*r0 of its float centre; 1e-12 covers fp error
    certified = dmin - 2 * (2 * np.sqrt(2) * r0) - 1e-12
    return dmin, certified


def verify(p, t, sym, radii=(1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7)):
    free, fixed = choose_fixed(p, t, sym)
    p, res = newton_square(p, free, t, sym)
    info = None
    cache = {}
    for big_jac in (False, True):
        for r0 in radii:
            ok, info = krawczyk(p, free, t, sym, r0, big_jac=big_jac, Gcache=cache)
            info["big_jac"] = big_jac
            if ok:
                break
            if info["CG_max"] > r0 * 0.5 and r0 == radii[-1]:
                break
        if ok:
            break
    dmin, dcert = min_dist(p, sym, info["r"])
    info.update(ok=bool(ok and dcert > 0), newton_res=float(res), dmin=dmin,
                dmin_certified_lower=float(dcert))
    return p, free, fixed, info


def record(t, sym, p, free, fixed, info):
    N = p.size // 2
    return dict(t=t, antipodal=sym,
                points_in_design=2 * N if sym else N,
                free_points=N,
                stereographic_u_hex=[float(a).hex() for a in p[:N]],
                stereographic_v_hex=[float(a).hex() for a in p[N:]],
                fixed_coordinate_indices=[int(i) for i in fixed],
                box_radius=info["r"], **{k: v for k, v in info.items() if k != "r"})


# ---------------------------------------------------------------------------
# High-precision centre: q~ is a dyadic rational with P fractional bits.
from bigiv import P as BP, ONE as BONE, BIv as _BIv
from fractions import Fraction


def _rows_big_exact(cint, rint, t, sym):
    """cint, rint: object arrays of ints (scaled by 2^P); box = cint ± rint."""
    N = cint.size // 2
    u = _BIv(cint[:N] - rint[:N], cint[:N] + rint[:N])
    v = _BIv(cint[N:] - rint[N:], cint[N:] + rint[N:])
    x, y, z = stereo(u, v, "iv", _BIv)
    B = eval_basis(x, y, z, t, "iv", _BIv)
    mk = row_mask(t, sym)
    return [b for b, k in zip(B, mk) if k]


def refine_hp(p, free, t, sym, iters=4):
    cint = np.array([int(Fraction(float(a)) * BONE) for a in p], dtype=object)
    zero = np.zeros(p.size, dtype=object)
    _, J = residual_and_jac_sym(p, t, sym)
    Jf = J[:, free]
    hist = []
    for _ in range(iters):
        rows = _rows_big_exact(cint, zero, t, sym)
        G = np.array([float(Fraction(int(b.v.lo.sum() + b.v.hi.sum()), 2 * BONE)) for b in rows])
        hist.append(np.abs(G).max())
        if hist[-1] < 1e-30:
            break
        dq = np.linalg.solve(Jf, -G)
        cint[free] = cint[free] + np.array([int(round(d * 2.0 ** 200)) << (BP - 200) for d in dq], dtype=object)
    return cint, hist


def krawczyk_hp(cint, free, t, sym, r0_exp):
    """Box radius r0 = 2^r0_exp (exact)."""
    n = cint.size
    m = free.size
    zero = np.zeros(n, dtype=object)
    rows = _rows_big_exact(cint, zero, t, sym)
    flo = to_float_down(np.array([b.v.lo.sum() for b in rows], dtype=object))
    fhi = to_float_up(np.array([b.v.hi.sum() for b in rows], dtype=object))
    rint = zero.copy()
    rint[free] = 1 << (BP + r0_exp)
    rows_b = _rows_big_exact(cint, rint, t, sym)
    Jlo = np.empty((m, m)); Jhi = np.empty((m, m))
    for k, b in enumerate(rows_b):
        Jlo[k] = to_float_down(np.concatenate([b.du.lo, b.dv.lo])[free])
        Jhi[k] = to_float_up(np.concatenate([b.du.hi, b.dv.hi])[free])
    r0 = 2.0 ** r0_exp
    Jc = 0.5 * (Jlo + Jhi)
    Jr = np.maximum(up(Jhi - Jc), up(Jc - Jlo))
    fc = 0.5 * (flo + fhi)
    fr = np.maximum(up(fhi - fc), up(fc - flo))
    C = np.linalg.inv(Jc)
    absC = np.abs(C)
    P1, E1 = mm(C, Jc)
    D = np.eye(m) - P1
    Mup = up(np.abs(D) * SAFE + E1 + ub_nonneg(absC, Jr))
    P2, E2 = mm(C, fc[:, None])
    cf = up(np.abs(P2[:, 0]) * SAFE + E2[:, 0] + ub_nonneg(absC, fr[:, None])[:, 0])
    rvec = np.full(m, r0)
    Mr = ub_nonneg(Mup, rvec[:, None])[:, 0]
    rK = up((cf + Mr) * SAFE)
    ok = bool(np.all(rK < rvec))
    return ok, dict(r=r0, rK_max=float(rK.max()), CG_max=float(cf.max()),
                    Mnorm_inf=float(Mup.sum(1).max()), Gwidth=float(fr.max()),
                    cond_est=float(np.linalg.cond(Jc)), big_jac=True, hp_centre=True)


def verify_hp(p, t, sym, exps=(-70, -64, -58)):
    free, fixed = choose_fixed(p, t, sym)
    p, res = newton_square(p, free, t, sym)
    cint, hist = refine_hp(p, free, t, sym)
    info = None
    for e in exps:
        ok, info = krawczyk_hp(cint, free, t, sym, e)
        if ok:
            break
    pc = np.array([float(Fraction(int(a), BONE)) for a in cint])
    dmin, dcert = min_dist(pc, sym, info["r"])
    info.update(ok=bool(ok and dcert > 0), newton_res=float(res), hp_residual_history=[float(h) for h in hist],
                dmin=dmin, dmin_certified_lower=float(dcert - 1e-12))
    return pc, cint, free, fixed, info


def record_hp(t, sym, cint, free, fixed, info):
    N = cint.size // 2
    return dict(t=t, antipodal=sym, points_in_design=2 * N if sym else N, free_points=N,
                coordinate_denominator=f"2^{BP}",
                stereographic_u_numerators_hex=[hex(int(a)) for a in cint[:N]],
                stereographic_v_numerators_hex=[hex(int(a)) for a in cint[N:]],
                stereographic_u_hex=[float(Fraction(int(a), BONE)).hex() for a in cint[:N]],
                stereographic_v_hex=[float(Fraction(int(a), BONE)).hex() for a in cint[N:]],
                fixed_coordinate_indices=[int(i) for i in fixed],
                box_radius=info["r"], **{k: v for k, v in info.items() if k != "r"})
