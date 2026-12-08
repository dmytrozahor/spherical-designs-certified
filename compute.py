"""Compute and certify a design:  python3 compute.py t [t ...]  (writes certificates/tXXX.json)."""
import json, os, sys, time
import numpy as np
from solve import find_design
from verify import verify_hp, record_hp

os.makedirs("certificates", exist_ok=True)


def target(t):
    if t % 2 == 0:
        return ((t + 1) ** 2 + 1) // 2 + 1, False      # Womersley N-hat(2,t)
    return -(-(t * t + t + 4) // 4), True                 # Womersley N-bar(2,t)/2


def attempt(t, M, sym, seeds):
    for seed in seeds:
        t0 = time.time()
        p, res = find_design(t, M, sym=sym, seed=seed, tries=3)
        if res > 1e-10:
            print(f"t={t} M={M} seed={seed}: numerics failed res={res:.1e} ({time.time()-t0:.0f}s)", flush=True)
            continue
        try:
            pc, cint, free, fixed, info = verify_hp(p, t, sym)
        except Exception as e:
            print(f"t={t} M={M} seed={seed}: verify error {e}", flush=True)
            continue
        print(f"t={t} N={2*M if sym else M} seed={seed}: ok={info['ok']} r={info['r']:.0e} "
              f"rK={info['rK_max']:.1e} cond={info['cond_est']:.1e} dmin={info['dmin']:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        if info["ok"]:
            return record_hp(t, sym, cint, free, fixed, info)
    return None


if __name__ == "__main__":
    ts = [int(a) for a in sys.argv[1:]]
    for t in ts:
        M, sym = target(t)
        fn = f"certificates/t{t:03d}.json"
        if os.path.exists(fn):
            continue
        rec = attempt(t, M, sym, seeds=range(3))
        for extra in (1, 2, 3):
            if rec is not None:
                break
            rec = attempt(t, M + extra, sym, seeds=range(2))
        if rec is not None:
            json.dump(rec, open(fn, "w"))
        else:
            print(f"t={t}: FAILED", flush=True)
