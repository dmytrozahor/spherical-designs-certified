"""Spherical t-designs on S^2: harmonic basis, float and interval evaluation.

Parametrisation: point i has stereographic coordinates (u_i, v_i) (projection
from the north pole), so
    s = u^2 + v^2,  w = 1/(1+s),
    x = 2u w,  y = 2v w,  z = (s-1) w.
Every (u, v) in R^2 gives a point on S^2 exactly (no normalisation needed).

Basis of spherical harmonics of degree 1..t (restricted to S^2):
    h_{l,m,c} = Q_l^m(z) * Re (x+iy)^m ,  m = 0..l
    h_{l,m,s} = Q_l^m(z) * Im (x+iy)^m ,  m = 1..l
with Q_m^m = 1, Q_{m-1}^m = 0 and the exact rational recurrence
    (l-m+1) Q_{l+1}^m = (2l+1) z Q_l^m - (l+m) Q_{l-1}^m .
Q_l^m = P_l^{(m)} / (2m-1)!!  (m-th derivative of the Legendre polynomial),
so on S^2, h_{l,m,*} is a non-zero constant multiple of the real spherical
harmonic Y_{l,m}.  These (t+1)^2 - 1 functions span all harmonics of degree
1..t, hence X is a t-design  <=>  sum_i h(x_i) = 0 for every basis function h.
Each row is additionally multiplied by an exact power of two (approximate L2
normalisation) - this does not change the zero set.
"""
import math
import numpy as np

INF = np.inf


# ---------------------------------------------------------------- intervals
def dn(a):
    return np.nextafter(a, -INF)


def up(a):
    return np.nextafter(a, INF)


class Iv:
    """Interval arrays [lo, hi]; every operation is rounded outward by one ulp.
    Basic IEEE operations (+,-,*,/) are correctly rounded, so the true result
    of the operation on any reals inside the operands lies in the returned
    interval."""
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        self.lo = np.asarray(lo, dtype=float)
        self.hi = self.lo if hi is None else np.asarray(hi, dtype=float)

    @staticmethod
    def const(c):
        return Iv(np.float64(c), np.float64(c))

    @staticmethod
    def rational(p, q):
        x = np.float64(p) / np.float64(q)   # p, q small integers: exact floats
        return Iv(dn(x), up(x))

    def __add__(self, o):
        return Iv(dn(self.lo + o.lo), up(self.hi + o.hi))

    def __sub__(self, o):
        return Iv(dn(self.lo - o.hi), up(self.hi - o.lo))

    def __neg__(self):
        return Iv(-self.hi, -self.lo)

    def __mul__(self, o):
        a, b, c, d = self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi
        lo = np.minimum(np.minimum(a, b), np.minimum(c, d))
        hi = np.maximum(np.maximum(a, b), np.maximum(c, d))
        return Iv(dn(lo), up(hi))

    def recip_pos(self):
        assert np.all(self.lo > 0)
        return Iv(dn(1.0 / self.hi), up(1.0 / self.lo))


class Dual:
    """Value + gradient w.r.t. the point's own (u, v). Components are either
    float arrays (numerics) or Iv (rigorous)."""
    __slots__ = ("v", "du", "dv")

    def __init__(self, v, du, dv):
        self.v, self.du, self.dv = v, du, dv

    def __add__(self, o):
        return Dual(self.v + o.v, self.du + o.du, self.dv + o.dv)

    def __sub__(self, o):
        return Dual(self.v - o.v, self.du - o.du, self.dv - o.dv)

    def __mul__(self, o):
        return Dual(self.v * o.v, self.v * o.du + self.du * o.v,
                    self.v * o.dv + self.dv * o.v)

    def scale(self, c):  # c: float or Iv constant
        return Dual(c * self.v if not isinstance(c, Iv) else c * self.v,
                    c * self.du if not isinstance(c, Iv) else c * self.du,
                    c * self.dv if not isinstance(c, Iv) else c * self.dv)


# ------------------------------------------------------------- basis setup
def basis_index(t):
    idx = []
    for m in range(0, t + 1):
        for l in range(max(m, 1), t + 1):
            idx.append((l, m, 0))
            if m > 0:
                idx.append((l, m, 1))
    return idx


def row_scales(t):
    """Exact powers of two ~ 1/||h_{l,m}||_{L2(normalised measure)}."""
    sc = {}
    for m in range(0, t + 1):
        for l in range(max(m, 1), t + 1):
            # ||P_l^m||^2 on [-1,1] = 2/(2l+1) (l+m)!/(l-m)!, divide by ((2m-1)!!)^2
            lg = (math.log(2.0 / (2 * l + 1)) + math.lgamma(l + m + 1)
                  - math.lgamma(l - m + 1) - 2 * log_double_fact(2 * m - 1))
            ang = 0.5 if m > 0 else 1.0           # mean of cos^2 / 1 over phi
            ln_norm2 = lg + math.log(ang) - math.log(2.0)   # mean over sphere
            e = round(-0.5 * ln_norm2 / math.log(2.0))
            sc[(l, m)] = 2.0 ** e
    return sc


def log_double_fact(n):
    if n <= 0:
        return 0.0
    return sum(math.log(k) for k in range(n, 0, -2))


def eval_basis(x, y, z, t, mode, cls=None):
    """x, y, z: Dual objects. mode: 'float' or 'iv'.
    Returns list of Dual, ordered as basis_index(t)."""
    if mode == "float":
        n = np.shape(x.v)
        one = Dual(np.ones(n), np.zeros(n), np.zeros(n))
        zero = Dual(np.zeros(n), np.zeros(n), np.zeros(n))

        def cmul(c, d):
            return d.scale(c)

        def rat(p, q):
            return p / q
    else:
        cls = cls or Iv
        n = np.shape(x.v.lo)

        def ivc(c):
            if cls is Iv:
                return Iv(np.full(n, c), np.full(n, c))
            return cls.full(n, c)
        one = Dual(ivc(1.0), ivc(0.0), ivc(0.0))
        zero = Dual(ivc(0.0), ivc(0.0), ivc(0.0))

        def cmul(c, d):
            return Dual(c * d.v, c * d.du, c * d.dv)

        def rat(p, q):
            return cls.rational(p, q)

    re, im = [one], [zero]
    for m in range(1, t + 1):
        re.append(re[-1] * x - im[-1] * y)
        im.append(re[-2] * y + im[-1] * x)
    sc = row_scales(t)
    out = []
    for m in range(0, t + 1):
        Qp, Q = None, one
        for l in range(m, t + 1):
            if l >= 1:
                s = sc[(l, m)]
                sv = s if mode == "float" else cls.const(s)
                out.append(cmul(sv, Q * re[m]))
                if m > 0:
                    out.append(cmul(sv, Q * im[m]))
            if l < t:
                a = rat(2 * l + 1, l - m + 1)
                Qn = cmul(a, z * Q)
                if Qp is not None:
                    Qn = Qn - cmul(rat(l + m, l - m + 1), Qp)
                Qp, Q = Q, Qn
    return out


def stereo(u, v, mode, cls=None):
    """Dual x, y, z from stereographic (u, v)."""
    if mode == "float":
        n = np.shape(u)
        U = Dual(u, np.ones(n), np.zeros(n))
        V = Dual(v, np.zeros(n), np.ones(n))
        s = U * U + V * V
        wv = 1.0 / (1.0 + s.v)
        w = Dual(wv, -wv * wv * s.du, -wv * wv * s.dv)
        two = 2.0
        x = (U * w).scale(two)
        y = (V * w).scale(two)
        z = (s - Dual(np.ones(n), np.zeros(n), np.zeros(n))) * w
        return x, y, z
    else:
        cls = cls or Iv
        n = np.shape(u.lo)

        def full(c):
            return Iv(np.full(n, c)) if cls is Iv else cls.full(n, c)
        z0, o1 = full(0.0), full(1.0)
        U = Dual(u, o1, z0)
        V = Dual(v, z0, o1)
        s = U * U + V * V
        onep = full(1.0) + s.v
        wv = onep.recip_pos()
        ww = wv * wv
        w = Dual(wv, -(ww * s.du), -(ww * s.dv))
        two = cls.const(2.0)
        x = Dual(two * (U * w).v, two * (U * w).du, two * (U * w).dv)
        y = Dual(two * (V * w).v, two * (V * w).du, two * (V * w).dv)
        one = Dual(full(1.0), z0, z0)
        z = (s - one) * w
        return x, y, z


# ----------------------------------------------------------- float numerics
def residual_and_jac(p, t):
    """p = [u_1..u_N, v_1..v_N]. Returns F (m,), J (m, 2N)."""
    N = p.size // 2
    u, v = p[:N], p[N:]
    x, y, z = stereo(u, v, "float")
    B = eval_basis(x, y, z, t, "float")
    F = np.array([b.v.sum() for b in B])
    J = np.zeros((len(B), 2 * N))
    for k, b in enumerate(B):
        J[k, :N] = b.du
        J[k, N:] = b.dv
    return F, J


def to_xyz(p):
    N = p.size // 2
    u, v = p[:N], p[N:]
    s = u * u + v * v
    return np.stack([2 * u / (1 + s), 2 * v / (1 + s), (s - 1) / (1 + s)], 1)


def from_xyz(X):
    # inverse stereographic from north pole: u = x/(1-z), v = y/(1-z)
    return np.concatenate([X[:, 0] / (1 - X[:, 2]), X[:, 1] / (1 - X[:, 2])])


def row_mask(t, sym):
    """Rows used. sym=True (antipodal, t odd): only even degrees l, since odd-degree
    harmonics are odd functions and cancel exactly on X ∪ (-X)."""
    idx = basis_index(t)
    if not sym:
        return np.ones(len(idx), bool)
    return np.array([l % 2 == 0 for (l, m, k) in idx])


def residual_and_jac_sym(p, t, sym):
    F, J = residual_and_jac(p, t)
    mk = row_mask(t, sym)
    return F[mk], J[mk]
