#!/usr/bin/env python3
"""Compare two .jpulscand (or one .jpulscand vs a PULSCAN .pulscand) candidate files.

Jerk vs Jerk: candidates are matched on (harmonic, template, rbin).
Usage: compare_cands.py A.jpulscand B.jpulscand
"""
import sys
import numpy as np


def load(fn):
    names = open(fn).readline().split()
    d = np.genfromtxt(fn, skip_header=1, names=names)
    return np.atleast_1d(d)


def key(d):
    return {(int(h), int(t), round(float(r), 2)): i
            for i, (h, t, r) in enumerate(zip(d["harmonic"], d["template"], d["rbin"]))}


def main(a, b):
    A, B = load(a), load(b)
    ka, kb = key(A), key(B)
    common = sorted(set(ka) & set(kb))
    print(f"A: {len(A)} cands   B: {len(B)} cands   matched: {len(common)}   "
          f"only A: {len(set(ka) - set(kb))}   only B: {len(set(kb) - set(ka))}")
    if common:
        ia = np.array([ka[k] for k in common]); ib = np.array([kb[k] for k in common])
        ds = np.abs(A["sigma"][ia] - B["sigma"][ib])
        dp = np.abs(A["power"][ia] - B["power"][ib]) / np.maximum(np.abs(A["power"][ia]), 1e-30)
        print(f"  max |dsigma| = {ds.max():.3g}   max rel dpower = {dp.max():.3g}")
    for name, only, D, k in (("A", set(ka) - set(kb), A, ka), ("B", set(kb) - set(ka), B, kb)):
        if only:
            idx = np.array([k[x] for x in only])
            s = D["sigma"][idx]
            print(f"  only in {name}: sigma range {s.min():.3f} .. {s.max():.3f} (top 3: "
                  + ", ".join(f"z={D['z'][i]:.0f} w={D['w'][i]:.0f} r={D['rbin'][i]:.2f} s={D['sigma'][i]:.3f}"
                              for i in idx[np.argsort(-s)][:3]) + ")")
    # top-10 agreement
    ta = [(int(A['template'][i]), int(A['harmonic'][i]), round(float(A['rbin'][i]), 2)) for i in range(min(10, len(A)))]
    tb = [(int(B['template'][i]), int(B['harmonic'][i]), round(float(B['rbin'][i]), 2)) for i in range(min(10, len(B)))]
    print(f"  top-10 identical (order incl.): {ta == tb}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
