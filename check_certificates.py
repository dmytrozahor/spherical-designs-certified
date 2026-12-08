"""Re-check stored certificates without any numerical optimisation.

For each certificates/tXXX.json: rebuild the exact centre (numerators / 2^256),
run the Krawczyk test on the stored box radius, and check that the points are
distinct.  Usage:  python3 check_certificates.py [t ...]
"""
import json, glob, math, sys, time
from fractions import Fraction
import numpy as np
from bigiv import ONE
from verify import krawczyk_hp, min_dist


def check(fn):
    r = json.load(open(fn))
    t, sym = r["t"], r["antipodal"]
    cint = np.array([int(h, 16) for h in r["stereographic_u_numerators_hex"]
                     + r["stereographic_v_numerators_hex"]], dtype=object)
    fixed = set(r["fixed_coordinate_indices"])
    free = np.array([i for i in range(cint.size) if i not in fixed])
    e = round(math.log2(r["box_radius"]))
    assert 2.0 ** e == r["box_radius"]
    ok, info = krawczyk_hp(cint, free, t, sym, e)
    pc = np.array([float(Fraction(int(a), ONE)) for a in cint])
    _, dcert = min_dist(pc, sym, info["r"])
    return t, r["points_in_design"], ok and dcert - 1e-12 > 0, info["rK_max"], info["r"]


if __name__ == "__main__":
    ts = {int(a) for a in sys.argv[1:]}
    allok = True
    for fn in sorted(glob.glob("certificates/t*.json")):
        if ts and int(fn[-8:-5]) not in ts:
            continue
        t0 = time.time()
        t, N, ok, rk, r = check(fn)
        allok &= ok
        print(f"t={t:3d}  N={N:5d}  {'VERIFIED' if ok else 'FAILED'}  "
              f"Krawczyk radius {rk:.1e} < box radius {r:.1e}  ({time.time()-t0:.1f}s)", flush=True)
    print("ALL VERIFIED" if allok else "SOME FAILED")
