#!/usr/bin/env python3
"""
Jerk PULSCAN - Python reference implementation (numpy + scipy)

Searches a PRESTO .fft power spectrum with a bank of "recursive boxcar" jerk
templates: each template is a sum of n boxcars of different widths that
approximates how a signal with frequency derivative z and second derivative w
spreads its power across Fourier bins. The summed kernel is convolved over the
spectrum and the maximum per chunk is kept for every template, as in PULSCAN.

This mirrors jerk_pulscan.c operation-for-operation (same templates, same
float32 normalisation and harmonic sums, same float64 running sums), so the
two should produce identical candidates. It is the readable reference, not
the fast one.

Usage:
    python3 jerk_pulscan.py file.fft [-zmax 200] [-zstep 2] [-wmax 600] [-wstep 20]
        [-nbox 4] [-numharm 1] [-sigma 2.0] [-chunkwidth 32768]
        [-normalizechunkwidth N] [-templates FILE] [-dumptemplates FILE]

Based on PULSCAN by J. White, K. Adamek, J. Roy, S. Ransom, W. Armour (2023).
"""

import argparse
import math
import os
import sys
import time

import numpy as np
from scipy.special import ndtri

SPEED_OF_LIGHT = 299792458.0
FINE = 32  # sub-bins per bin used to build templates (JP_FINE in jerk_common.h)


# --------------------------------------------------------------------------- #
#  Templates                                                                  #
# --------------------------------------------------------------------------- #

class Template:
    __slots__ = ("z", "w", "rmid_offset", "boxes", "length", "s1", "s2")

    def __init__(self, z, w, rmid_offset, boxes):
        self.z = float(z)
        self.w = float(w)
        self.rmid_offset = float(rmid_offset)
        self.boxes = boxes  # list of (start, width, weight)
        self.length = max(s + wd for s, wd, _ in boxes)
        K = np.zeros(self.length)
        for s, wd, a in boxes:
            K[s:s + wd] += np.float32(a)
        self.s1 = float(np.sum(K))
        self.s2 = float(np.sum(K * K))


def build_template(z, w, nbox):
    """Recursive-boxcar approximation of the power spread of a (z, w) signal.

    Drift: r(u) = z u + (w/2) u^2,  u = t/T in [0, 1].  The time spent per
    bin (enveloped over the unknown sub-bin start offset) is quantised into
    `nbox` equal-height levels; each level is one boxcar and the kernel is
    their sum (layer cake).  Identical levels are merged into one boxcar with
    summed weight, so w = 0 gives PULSCAN's single boxcar of z+1 bins.
    """
    rmin, rmax = 0.0, z + 0.5 * w
    if rmax < rmin:
        rmin, rmax = rmax, rmin
    if w != 0.0:
        us = -z / w
        if 0.0 < us < 1.0:
            rs = z * us + 0.5 * w * us * us
            rmin = min(rmin, rs)
            rmax = max(rmax, rs)
    span = rmax - rmin
    nf = int(math.floor(span * FINE)) + 1
    M = max(4096, 8 * nf)

    u = (np.arange(M, dtype=np.float64) + 0.5) / M
    r = z * u + 0.5 * w * u * u
    f = np.floor((r - rmin) * FINE).astype(np.int64)
    np.clip(f, 0, nf - 1, out=f)
    CF = np.zeros(nf + 1, dtype=np.int64)
    CF[1:] = np.cumsum(np.bincount(f, minlength=nf))

    L = int(math.floor(span)) + 2
    env = np.zeros(L, dtype=np.int64)
    b = np.arange(L)[:, None]
    j = np.arange(FINE)[None, :]
    s = b * FINE - j
    e = np.minimum(s + FINE, nf)
    s = np.maximum(s, 0)
    cnt = np.where(e > s, CF[np.maximum(e, 0)] - CF[np.minimum(s, nf)], 0)
    env[:] = cnt.max(axis=1)

    nz = np.nonzero(env)[0]
    first, last = int(nz[0]), int(nz[-1])
    env = env[first:last + 1]
    hmax = float(env.max())
    q = np.ceil(float(nbox) * env.astype(np.float64) / hmax - 1e-9).astype(np.int64)
    np.clip(q, 0, nbox, out=q)

    boxes = []
    for k in range(1, nbox + 1):
        idx = np.nonzero(q >= k)[0]
        if idx.size == 0:
            break
        st, wd = int(idx[0]), int(idx[-1] - idx[0] + 1)
        if boxes and boxes[-1][0] == st and boxes[-1][1] == wd:
            boxes[-1] = (st, wd, boxes[-1][2] + 1.0)
        else:
            boxes.append((st, wd, 1.0))

    rmid_offset = (z * 0.5 + 0.5 * w * 0.25) - rmin + 0.5 - first
    return Template(z, w, rmid_offset, boxes)


def build_template_bank(zmax, zstep, wmax, wstep, nbox):
    zstep = max(zstep, 1)
    wstep = max(wstep, 1)
    nbox = max(nbox, 1)
    nz = zmax // zstep + 1
    nw = (2 * wmax) // wstep + 1 if wmax > 0 else 1
    templates = []
    for iz in range(nz):
        for iw in range(nw):
            z = float(iz * zstep)
            w = float(-wmax + iw * wstep) if wmax > 0 else 0.0
            templates.append(build_template(z, w, nbox))
    trials_factor = max(zmax / 6.95, 1.0) * nw
    return templates, trials_factor


def write_template_bank(filename, templates, trials_factor):
    with open(filename, "w") as f:
        f.write("# Jerk PULSCAN template bank v1\n")
        f.write("# z w rmid_offset nbox [start width weight]*nbox\n")
        f.write("trials_factor %.10g\n" % trials_factor)
        for t in templates:
            f.write("%.6f %.6f %.9f %d" % (t.z, t.w, t.rmid_offset, len(t.boxes)))
            for s, wd, a in t.boxes:
                f.write(" %d %d %.6f" % (s, wd, a))
            f.write("\n")


def read_template_bank(filename):
    templates, trials_factor = [], None
    with open(filename) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("trials_factor"):
                trials_factor = float(line.split()[1])
                continue
            tok = line.split()
            z, w, rmid, nb = float(tok[0]), float(tok[1]), float(tok[2]), int(tok[3])
            boxes = []
            for k in range(nb):
                s, wd, a = tok[4 + 3 * k: 7 + 3 * k]
                boxes.append((int(s), int(wd), float(np.float32(a))))
            templates.append(Template(z, w, rmid, boxes))
    if not templates:
        sys.exit("No templates found in %s" % filename)
    if trials_factor is None or trials_factor <= 0:
        trials_factor = float(len(templates))
    return templates, trials_factor


# --------------------------------------------------------------------------- #
#  Statistics                                                                 #
# --------------------------------------------------------------------------- #

def log_gammaq(a, x):
    """log of the upper regularised incomplete gamma Q(a, x) (log space)."""
    if x <= 0.0:
        return 0.0
    gln = math.lgamma(a)
    if x < a + 1.0:
        ap, dl = a, 1.0 / a
        sm = dl
        for _ in range(1000000):
            ap += 1.0
            dl *= x / ap
            sm += dl
            if abs(dl) < abs(sm) * 1e-16:
                break
        P = math.exp(math.log(sm) - x + a * math.log(x) - gln)
        return -math.inf if P >= 1.0 else math.log1p(-P)
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 1000000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        dl = d * c
        h *= dl
        if abs(dl - 1.0) < 1e-15:
            break
    return math.log(h) - x + a * math.log(x) - gln


def equivalent_gaussian_sigma(logp):
    if logp >= 0.0:
        return 0.0
    if logp < -600.0:
        t = math.sqrt(-2.0 * logp)
        num = 2.515517 + t * (0.802853 + t * 0.010328)
        den = 1.0 + t * (1.432788 + t * (0.189269 + t * 0.001308))
        x = t - num / den
    else:
        x = -float(ndtri(math.exp(logp)))
    return max(x, 0.0)


def candidate_sigma(y, t, harmonic, num_trials):
    """Welch-Satterthwaite: y ~ c * chi2_nu, c = S2/S1, nu = 2 D S1^2/S2."""
    if y <= 0.0:
        return 0.0
    D = 0.5 * harmonic * (harmonic + 1)
    c = t.s2 / t.s1
    nu = 2.0 * D * t.s1 * t.s1 / t.s2
    logp = log_gammaq(0.5 * nu, 0.5 * (y / c)) + math.log(num_trials)
    return equivalent_gaussian_sigma(logp)


def power_threshold(t, harmonic, num_trials, sigma_threshold):
    D = 0.5 * harmonic * (harmonic + 1)
    lo, hi = 0.0, 2.0 * D * t.s1
    if hi <= 0:
        hi = 1.0
    guard = 0
    while candidate_sigma(hi, t, harmonic, num_trials) < sigma_threshold and guard < 200:
        lo, hi = hi, hi * 1.5
        guard += 1
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if candidate_sigma(mid, t, harmonic, num_trials) < sigma_threshold:
            lo = mid
        else:
            hi = mid
    return lo


# --------------------------------------------------------------------------- #
#  Input / preprocessing                                                      #
# --------------------------------------------------------------------------- #

def read_tsamp(fftfile):
    inf = fftfile[:-4] + ".inf" if fftfile.endswith(".fft") else fftfile + ".inf"
    with open(inf) as f:
        for line in f:
            if "Width of each time series bin (sec)" in line:
                return float(line.split("=")[1])
    sys.exit("Could not find the width of each time series bin in %s" % inf)


def _norm_rows(a):
    """PULSCAN normalisation of each row: (x - median) / (1.4826 * MAD), lower medians, float32."""
    n = a.shape[1]
    k = (n - 1) // 2
    med = np.partition(a, k, axis=1)[:, k:k + 1]
    dev = np.abs(a - med)
    mad = np.partition(dev, k, axis=1)[:, k:k + 1] * np.float32(1.4826)
    out = a.copy()
    ok = (mad[:, 0] != 0)
    out[ok] = (a[ok] - med[ok]) / mad[ok]
    return out


def normalised_powers(data, chunk):
    re = data[0::2]
    im = data[1::2]
    N = re.size
    nfull = N // chunk
    out_re = np.empty(N, dtype=np.float32)
    out_im = np.empty(N, dtype=np.float32)
    if nfull:
        out_re[:nfull * chunk] = _norm_rows(re[:nfull * chunk].reshape(nfull, chunk)).ravel()
        out_im[:nfull * chunk] = _norm_rows(im[:nfull * chunk].reshape(nfull, chunk)).ravel()
    if nfull * chunk < N:
        out_re[nfull * chunk:] = _norm_rows(re[nfull * chunk:][None, :])[0]
        out_im[nfull * chunk:] = _norm_rows(im[nfull * chunk:][None, :])[0]
    P = out_re * out_re + out_im * out_im
    P[0] = 0.0
    return P


def harmonic_sum(P, H):
    """X_j = sum_{h=1..H} sum_{k=0..h-1} P[h j + k], j < N/H (float32, C order of adds)."""
    n = P.size // H
    acc = np.zeros(n, dtype=np.float32)
    for h in range(1, H + 1):
        part = np.zeros(n, dtype=np.float32)
        for k in range(h):
            part = part + P[k::h][:n]
        acc = acc + part
    return acc


# --------------------------------------------------------------------------- #
#  Search                                                                     #
# --------------------------------------------------------------------------- #

def search_harmonic(X, templates, chunkwidth, Lmax):
    """Per (template, chunk): max of the recursive-boxcar convolution and its index."""
    N_h = X.size
    Xp = np.zeros(N_h + Lmax + 1, dtype=np.float32)
    Xp[:N_h] = X
    nchunks = (N_h + chunkwidth - 1) // chunkwidth
    nt = len(templates)
    best_y = np.empty((nt, nchunks))
    best_i = np.empty((nt, nchunks), dtype=np.int64)
    C = np.empty(chunkwidth + Lmax + 1)
    for c in range(nchunks):
        base = c * chunkwidth
        cw = min(chunkwidth, N_h - base)
        # running (recursive) sum over chunk + halo, float64
        C[0] = 0.0
        np.cumsum(Xp[base:base + cw + Lmax].astype(np.float64), out=C[1:cw + Lmax + 1])
        for ti, t in enumerate(templates):
            y = np.zeros(cw)
            for s, wd, a in t.boxes:
                y += float(np.float32(a)) * (C[s + wd:s + wd + cw] - C[s:s + cw])
            mi = int(np.argmax(y))
            best_y[ti, c] = y[mi]
            best_i[ti, c] = base + mi
    return best_y, best_i


def output_filename(fftfile, zmax, wmax, numharm, nbox, tag):
    base = fftfile[:-4] if fftfile.endswith(".fft") else fftfile
    return "%s_JERK_ZMAX_%d_WMAX_%d_NUMHARM_%d_NBOX_%d_%s.jpulscand" % (base, zmax, wmax, numharm, nbox, tag)


def write_candidates(filename, cands, T):
    cands.sort(key=lambda c: (-c["sigma"], c["r"]))
    with open(filename, "w") as f:
        f.write("%10s %12s %12s %14s %12s %14s %10s %16s %10s %14s %14s %8s %8s\n" % (
            "sigma", "power", "period_ms", "frequency_hz", "rbin", "f-dot", "z",
            "f-ddot", "w", "acceleration", "jerk", "harmonic", "template"))
        for c in cands:
            freq = c["r"] / T
            fdot = c["z"] / (T * T)
            fddot = c["w"] / (T * T * T)
            period_ms = 1000.0 / freq if freq != 0 else 0.0
            accel = fdot * SPEED_OF_LIGHT / freq if freq != 0 else 0.0
            jerk = fddot * SPEED_OF_LIGHT / freq if freq != 0 else 0.0
            f.write("%10.4f %12.4f %12.6f %14.6f %12.2f %14.8e %10.1f %16.8e %10.1f %14.6f %14.6e %8d %8d\n" % (
                c["sigma"], c["power"], period_ms, freq, c["r"], fdot, c["z"], fddot, c["w"],
                accel, jerk, c["harmonic"], c["template"]))


def main():
    ap = argparse.ArgumentParser(description="Jerk PULSCAN (Python reference): recursive boxcar jerk search")
    ap.add_argument("file", help="input .fft file (with matching .inf)")
    ap.add_argument("-zmax", type=int, default=200)
    ap.add_argument("-zstep", type=int, default=2)
    ap.add_argument("-wmax", type=int, default=600)
    ap.add_argument("-wstep", type=int, default=20)
    ap.add_argument("-nbox", type=int, default=4, help="boxcars per recursive-boxcar template")
    ap.add_argument("-numharm", type=int, default=1)
    ap.add_argument("-sigma", type=float, default=2.0)
    ap.add_argument("-chunkwidth", type=int, default=32768)
    ap.add_argument("-normalizechunkwidth", type=int, default=None)
    ap.add_argument("-templates", default=None, help="read template bank from file")
    ap.add_argument("-dumptemplates", default=None, help="write template bank to file and exit")
    ap.add_argument("-ncpus", type=int, default=1, help="ignored (C/GPU compatibility)")
    args = ap.parse_args()

    t_prog = time.time()
    norm_chunk = args.normalizechunkwidth if args.normalizechunkwidth else args.zmax * 30
    if norm_chunk < 1:
        norm_chunk = 6000

    t0 = time.time()
    if args.templates:
        templates, trials_factor = read_template_bank(args.templates)
        print("Read %d templates from %s" % (len(templates), args.templates))
    else:
        templates, trials_factor = build_template_bank(args.zmax, args.zstep, args.wmax, args.wstep, args.nbox)
    nboxes = sum(len(t.boxes) for t in templates)
    Lmax = max(t.length for t in templates)
    print("Template bank:              %d templates, %d boxcars (mean %.2f, max %d per template), max kernel length %d bins"
          % (len(templates), nboxes, nboxes / len(templates), max(len(t.boxes) for t in templates), Lmax))
    print("Building templates took    %f seconds" % (time.time() - t0))
    if args.dumptemplates:
        write_template_bank(args.dumptemplates, templates, trials_factor)
        print("Templates written to %s" % args.dumptemplates)
        return

    tsamp = read_tsamp(args.file)
    t0 = time.time()
    data = np.fromfile(args.file, dtype=np.float32)
    if data.size % 2:
        sys.exit("Data file does not contain an even number of floats")
    N = data.size // 2
    T = N * tsamp * 2.0
    print("Reading the data took      %f seconds" % (time.time() - t0))

    t0 = time.time()
    P = normalised_powers(data, norm_chunk)
    del data
    print("Normalizing the data took  %f seconds" % (time.time() - t0))

    cands = []
    print("------------- Beginning Search -------------")
    for H in range(1, args.numharm + 1):
        X = harmonic_sum(P, H)
        num_trials = X.size * trials_factor
        t0 = time.time()
        best_y, best_i = search_harmonic(X, templates, args.chunkwidth, Lmax)
        print("Searching (harmonic %d) took %f seconds" % (H, time.time() - t0))

        t0 = time.time()
        for ti, t in enumerate(templates):
            thr = power_threshold(t, H, num_trials, args.sigma)
            for c in np.nonzero(best_y[ti] >= thr)[0]:
                y = float(best_y[ti, c])
                sig = candidate_sigma(y, t, H, num_trials)
                if sig <= args.sigma:
                    continue
                idx = int(best_i[ti, c])
                cands.append(dict(sigma=sig, power=y * t.s1 / t.s2, r=idx + t.rmid_offset, index=idx,
                                  z=t.z, w=t.w, harmonic=H, template=ti))
        print("Producing output took      %f seconds" % (time.time() - t0))

    out = output_filename(args.file, args.zmax, args.wmax, args.numharm, args.nbox, "py")
    write_candidates(out, cands, T)
    print("--------------------------------------------")
    print("Total time spent was       %f seconds" % (time.time() - t_prog))
    print("%d candidates written to %s" % (len(cands), out))


if __name__ == "__main__":
    main()
