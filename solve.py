"""Numerical computation of spherical t-designs (not rigorous)."""
import numpy as np
from scipy.optimize import least_squares
from core import residual_and_jac_sym, to_xyz, from_xyz


def spiral(N):
    k = np.arange(N) + 0.5
    z = 1 - 2 * k / N
    phi = np.pi * (1 + 5 ** 0.5) * k
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


def rand_rot(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                     [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


def pole_away(X, rng, trials=4000):
    """Rotate X so the north pole is far from all points."""
    D = rng.normal(size=(trials, 3))
    D /= np.linalg.norm(D, axis=1)[:, None]
    best = D[np.argmin((X @ D.T).max(0))]
    # rotation taking best -> e_z
    e = np.array([0, 0, 1.0])
    v = np.cross(best, e)
    c = best @ e
    if np.linalg.norm(v) < 1e-12:
        R = np.eye(3) if c > 0 else np.diag([1, -1, -1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx / (1 + c)
    return X @ R.T


def gauss_newton(p, t, sym, iters=30, tol=1e-15):
    for _ in range(iters):
        F, J = residual_and_jac_sym(p, t, sym)
        if np.max(np.abs(F)) < tol:
            break
        dp = np.linalg.lstsq(J, -F, rcond=None)[0]
        p = p + dp
    F, _ = residual_and_jac_sym(p, t, sym)
    return p, np.max(np.abs(F))


def lm(p, t, sym, iters=600, tol=1e-14):
    """Levenberg-Marquardt with minimum-norm steps (underdetermined system)."""
    F, J = residual_and_jac_sym(p, t, sym)
    f = F @ F
    lam = 1e-3 * np.trace(J @ J.T) / J.shape[0]
    for _ in range(iters):
        if np.max(np.abs(F)) < tol:
            break
        A = J @ J.T
        A[np.diag_indices_from(A)] += lam
        try:
            y = np.linalg.solve(A, -F)
        except np.linalg.LinAlgError:
            lam *= 10
            continue
        pn = p + J.T @ y
        Fn, Jn = residual_and_jac_sym(pn, t, sym)
        fn = Fn @ Fn
        if fn < f:
            p, F, J, f = pn, Fn, Jn, fn
            lam = max(lam / 3, 1e-15)
        else:
            lam *= 4
            if lam > 1e12:
                break
    return p


def find_design(t, N, sym=False, seed=0, tries=6, verbose=False):
    """N = number of free points (antipodal: design has 2N points)."""
    rng = np.random.default_rng(seed)
    best = None
    for k in range(tries):
        X = (spiral(2 * N)[:N] if sym else spiral(N)) @ rand_rot(rng).T
        if k > 0:
            X = X + 0.02 * rng.normal(size=X.shape)
            X /= np.linalg.norm(X, axis=1)[:, None]
        X = pole_away(X, rng)
        p0 = from_xyz(X)
        p = lm(p0, t, sym)
        # re-centre pole and polish
        X = pole_away(to_xyz(p), rng)
        p, res = gauss_newton(from_xyz(X), t, sym)
        if verbose:
            print(f"  try {k}: res {res:.2e}")
        if best is None or res < best[1]:
            best = (p, res)
        if res < 1e-11:
            break
    return best
