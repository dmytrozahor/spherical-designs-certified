"""Rigorous interval arithmetic in binary fixed point with Python integers.
A value is stored as integers [lo, hi] meaning [lo*2^-P, hi*2^-P].
Addition/subtraction/summation are exact; products and quotients are rounded
outward (floor for lo, ceil for hi).  Conversion from floats is exact
(floats in use have exponents >= -P)."""
from fractions import Fraction
import numpy as np

P = 256
ONE = 1 << P


def _floor_shift(x):
    return x >> P


def _ceil_shift(x):
    return -((-x) >> P)


_fs = np.frompyfunc(_floor_shift, 1, 1)
_cs = np.frompyfunc(_ceil_shift, 1, 1)


def _f2int_exact(x):
    n, d = float(x).as_integer_ratio()
    q, r = divmod(n * ONE, d)
    assert r == 0, "float not representable in fixed point"
    return q


_f2i = np.frompyfunc(_f2int_exact, 1, 1)


def _divfloor(a, b):
    return a // b


def _divceil(a, b):
    return -((-a) // b)


_df = np.frompyfunc(_divfloor, 2, 1)
_dc = np.frompyfunc(_divceil, 2, 1)


def _to_float_down(a):
    f = float(Fraction(a, ONE))
    return np.nextafter(f, -np.inf) if Fraction(f) > Fraction(a, ONE) else f


def _to_float_up(a):
    f = float(Fraction(a, ONE))
    return np.nextafter(f, np.inf) if Fraction(f) < Fraction(a, ONE) else f


to_float_down = np.vectorize(_to_float_down, otypes=[float])
to_float_up = np.vectorize(_to_float_up, otypes=[float])


class BIv:
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        self.lo = lo
        self.hi = lo if hi is None else hi

    @staticmethod
    def from_float_bounds(lo, hi):
        lo = np.asarray(lo, float)
        hi = np.asarray(hi, float)
        return BIv(_f2i(lo).astype(object), _f2i(hi).astype(object))

    @staticmethod
    def full(shape, c):   # c exact float constant
        v = np.empty(shape, dtype=object)
        v[...] = _f2int_exact(c)
        return BIv(v, v.copy())

    @staticmethod
    def const(c):
        v = _f2int_exact(c)
        return BIv(v, v)

    @staticmethod
    def rational(p, q):
        return BIv((p * ONE) // q, -((-p * ONE) // q))

    def __add__(self, o):
        return BIv(self.lo + o.lo, self.hi + o.hi)

    def __sub__(self, o):
        return BIv(self.lo - o.hi, self.hi - o.lo)

    def __neg__(self):
        return BIv(-self.hi, -self.lo)

    def __mul__(self, o):
        a, b, c, d = self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi
        lo = np.minimum(np.minimum(a, b), np.minimum(c, d))
        hi = np.maximum(np.maximum(a, b), np.maximum(c, d))
        return BIv(_fs(lo), _cs(hi))

    def recip_pos(self):
        assert np.all(self.lo > 0)
        return BIv(_df(ONE * ONE, self.hi), _dc(ONE * ONE, self.lo))

    def sum(self, axis=-1):
        return BIv(np.sum(self.lo, axis=axis), np.sum(self.hi, axis=axis))
