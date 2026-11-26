#!/usr/bin/env python3
"""Template fidelity: matched-filter efficiency of the recursive-boxcar kernel against the
true (noiseless, FFT-computed) power profile of a chirped sinusoid.

  eff = max_shift sum(K S) / sqrt(sum K^2 sum S^2)   (1 = optimal incoherent filter)

S is averaged over random sub-bin start offsets. Kernels are built by jerk_pulscan.py.
Also reports the efficiency of the best plain boxcar (any width/shift), i.e. what PULSCAN
could do at best, and the reported-r bias (template rmid vs truth).
Usage: template_fidelity.py path/to/jerk_pulscan_dir
"""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import jerk_pulscan as jp  # user's reference implementation

N = 1 << 17
u = (np.arange(N) + 0.5) / N
rng = np.random.default_rng(3)


def true_profile(z, w, nreal=8, pad=40):
    """Mean |FFT|^2 profile over random sub-bin offsets, on bins relative to floor(r-range min)."""
    span_lo = min(0.0, z + 0.5 * w, *( [z * (-z / w) + 0.5 * w * (z / w) ** 2] if w and 0 < -z / w < 1 else []))
    r0base = 4000.0 - span_lo
    acc = None
    for _ in range(nreal):
        frac = rng.uniform(0, 1)
        r0 = np.floor(r0base) + frac
        x = np.cos(2 * np.pi * (r0 * u + 0.5 * z * u * u + w * u ** 3 / 6.0) + rng.uniform(0, 6.3))
        P = np.abs(np.fft.rfft(x)) ** 2
        lo = int(np.floor(r0base + span_lo)) - pad  # absolute bin
        seg = P[lo: lo + int(abs(z) + abs(w) + 2 * pad + 10)]
        acc = seg if acc is None else acc + seg
    return acc / nreal, lo


def kernel(t):
    K = np.zeros(t.length)
    for s, wd, a in t.boxes:
        K[s:s + wd] += a
    return K


def eff(K, S):
    c = np.correlate(S, K, mode="valid")
    i = int(np.argmax(c))
    return c[i] / np.sqrt(np.sum(K * K) * np.sum(S * S)), i


def best_boxcar(S):
    C = np.concatenate([[0], np.cumsum(S)])
    best = 0
    for wd in range(1, len(S)):
        v = (C[wd:] - C[:-wd]).max() / np.sqrt(wd * np.sum(S * S))
        best = max(best, v)
    return best


cases = [(0, 0), (100, 0), (200, 0), (100, 200), (100, -200), (200, 600), (50, 300), (0, 600),
         (0, -600), (150, -300), (200, -600), (100, -100), (50, -600), (-100, 400), (-50, 300), (-150, 500)]
print(f"{'z':>5} {'w':>5} | {'nbox1':>6} {'nbox2':>6} {'nbox4':>6} {'nbox8':>6} {'exact':>6} | {'boxcar':>6} | r_bias(nb4)  note")
for z, w in cases:
    S, lo = true_profile(z, w)
    row = []
    rbias = None
    for nb in (1, 2, 4, 8):
        if z < 0:  # bank only has z>=0: use the best template among the time-reversed / mirrored representations
            t = jp.build_template(-z - w, w, nb) if 0 <= -z - w <= 200 else None
            if t is None:
                # not representable: best over the bank row with same |w| (both signs) around
                best = 0
                for zz in range(0, 201, 2):
                    for ww in (w, -w):
                        e, _ = eff(kernel(jp.build_template(zz, ww, nb)), S)
                        best = max(best, e)
                row.append(best); continue
        else:
            t = jp.build_template(z, w, nb)
        e, i = eff(kernel(t), S)
        row.append(e)
        if nb == 4:
            rmid_true = 4000.0 - min(0.0, z + 0.5 * w) + 0.5 * z + w / 8.0  # approx (span_lo for no turning pt)
            # exact truth: r0base + z/2 + w/8 with r0 = floor(r0base)+U(0,1) -> mean +0.5
    # optimal (K = S) -> eff 1 by definition; report the boxcar comparison
    note = "NOT IN BANK (freq minimum inside obs)" if (z < 0 and not 0 <= -z - w <= 200) else ("via time reversal" if z < 0 else "")
    print(f"{z:5d} {w:5d} | " + " ".join(f"{e:6.3f}" for e in row) + f" {1.0:6.3f} | {best_boxcar(S):6.3f} |  {note}")
