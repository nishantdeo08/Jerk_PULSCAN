#!/usr/bin/env python3
"""
Jerk PULSCAN v3 - Python reference implementation (numpy + scipy)

Searches a PRESTO .fft power spectrum with a bank of "recursive boxcar" jerk templates.
Mirrors jerk_pulscan.c (same template construction, statistics, trials model and output
format); it is the readable reference, not the fast one.

v2 in one paragraph: templates are parameterised by the mid-observation z (z_mid >= 0 is one
half of the time-reversal symmetry, so nothing is duplicated and nothing is missed); the w = 0
row is PULSCAN's boxcar of width z+1; w != 0 kernels are a layer cake of the true expected
power profile (FFT of a noiseless chirp averaged over the sub-bin offset); identical kernels
are removed; tail probabilities use a saddlepoint approximation; the number of independent
trials is calibrated on simulated noise (shared cache with the C/CUDA versions) and PULSCAN
templates are scored with PULSCAN-only trials ("two looks", x2).

Templates are built with numpy's FFT, so in rare cases a level boundary can differ from the C
build by rounding. For bit-identical results, share the bank: `jerk_pulscan x.fft ...
-dumptemplates bank.txt` then `python3 jerk_pulscan.py data.fft -templates bank.txt`.

Usage:
    python3 jerk_pulscan.py file.fft [-zmax 200] [-zstep 2] [-wmax 600] [-wstep 20] [-nbox 4]
        [-numharm 1] [-sigma 2.0] [-chunkwidth 32768] [-normalizechunkwidth N]
        [-trials calib|pulscan] [-recalibrate] [-templates FILE] [-dumptemplates FILE]

Based on PULSCAN by J. White, K. Adamek, J. Roy, S. Ransom, W. Armour (2023).
"""

import argparse
import math
import os
import struct
import sys
import time

import numpy as np
from scipy.special import ndtri, gammaincc, gammaln  # noqa: F401

VERSION = "3.0"
SPEED_OF_LIGHT = 299792458.0
CAL_BINS = 1 << 23
CAL_CHUNK = 32768
CAL_SAFETY = 1.5
MOM_MAD_SCALE = np.float32(1.4210)


# --------------------------------------------------------------------------- #
#  Tail probabilities                                                         #
# --------------------------------------------------------------------------- #

def log_gammaq(a, x):
    """log of the upper regularised incomplete gamma Q(a, x) (log space, NR 6.2)."""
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


def log_norm_sf(x):
    if x < 8.0:
        return math.log(0.5 * math.erfc(x / math.sqrt(2.0)))
    x2 = x * x
    s = 1.0 - 1.0 / x2 + 3.0 / x2 ** 2 - 15.0 / x2 ** 3 + 105.0 / x2 ** 4
    return -0.5 * x2 - math.log(x) - 0.5 * math.log(2.0 * math.pi) + math.log(s)


def logsf_weighted(y, a, k):
    """log P(Y > y), Y = sum_j a_j Gamma(k_j, 2). Exact for one weight, else r* saddlepoint."""
    if y <= 0.0:
        return 0.0
    if len(a) == 1:
        return log_gammaq(k[0], y / (2.0 * a[0]))
    mean = sum(2.0 * aj * kj for aj, kj in zip(a, k))
    var = sum(4.0 * aj * aj * kj for aj, kj in zip(a, k))
    amax = max(a)
    if y <= mean + 1e-3 * math.sqrt(var):
        S1 = sum(aj * kj for aj, kj in zip(a, k)); S2 = sum(aj * aj * kj for aj, kj in zip(a, k))
        c, nu = S2 / S1, 2.0 * S1 * S1 / S2
        return log_gammaq(0.5 * nu, 0.5 * y / c)
    hi, lo = 1.0 / (2.0 * amax), 0.0
    s = 0.5 * hi
    for _ in range(200):
        K1 = K2 = 0.0
        for aj, kj in zip(a, k):
            q = 1.0 / (1.0 - 2.0 * aj * s)
            K1 += 2.0 * aj * kj * q
            K2 += 4.0 * aj * aj * kj * q * q
        f = K1 - y
        if f > 0:
            hi = s
        else:
            lo = s
        sn = s - f / K2
        if not (lo < sn < hi):
            sn = 0.5 * (lo + hi)
        if abs(sn - s) <= 1e-15 * abs(s) + 1e-300:
            s = sn
            break
        s = sn
    K = K2 = 0.0
    for aj, kj in zip(a, k):
        t = 1.0 - 2.0 * aj * s
        K -= kj * math.log(t)
        K2 += 4.0 * aj * aj * kj / (t * t)
    wsq = 2.0 * (s * y - K)
    if wsq <= 0.0:
        return math.log(0.5)
    wv = math.sqrt(wsq)
    uv = s * math.sqrt(K2)
    return log_norm_sf(wv + math.log(uv / wv) / wv)


def equivalent_gaussian_sigma(logp):
    if logp >= math.log(0.5):
        return 0.0
    if logp < -600.0:
        t = math.sqrt(-2.0 * logp)
        num = 2.515517 + t * (0.802853 + t * 0.010328)
        den = 1.0 + t * (1.432788 + t * (0.189269 + t * 0.001308))
        x = t - num / den
    else:
        x = -float(ndtri(math.exp(logp)))
    return max(x, 0.0)


# --------------------------------------------------------------------------- #
#  Templates                                                                  #
# --------------------------------------------------------------------------- #

class Template:
    __slots__ = ("z", "w", "rmid_offset", "boxes", "is_pulscan", "length", "s1", "s2", "wval", "wcnt", "eta")

    def __init__(self, z, w, rmid_offset, boxes, is_pulscan, eta=0.0):
        self.z, self.w, self.rmid_offset = float(z), float(w), float(rmid_offset)
        self.boxes = boxes  # list of (start, width, weight)
        self.is_pulscan = int(is_pulscan)
        self.eta = eta
        self.length = max(s + wd for s, wd, _ in boxes)
        K = np.zeros(self.length)
        for s, wd, a in boxes:
            K[s:s + wd] += np.float32(a)
        self.s1 = float(np.sum(K))
        self.s2 = float(np.sum(K * K))
        v, c = np.unique(K[K > 0], return_counts=True)
        self.wval, self.wcnt = [float(x) for x in v], [float(x) for x in c]

    def logp(self, y, H):
        D = 0.5 * H * (H + 1)
        return logsf_weighted(y, self.wval, [D * c for c in self.wcnt])


def true_profile(z, w):
    """S_j = int_{j-1}^{j} |A(f)|^2 df, f = bin offset from r_mid (mean over the sub-bin offset)."""
    P = 8
    maxoff = abs(z) * 0.5 + abs(w) * 0.125
    M = 64
    while M < 4.0 * maxoff + 64.0:
        M <<= 1
    L = M * P
    x = (np.arange(M) + 0.5) / M - 0.5
    sig = np.zeros(L, dtype=complex)
    sig[:M] = np.exp(2j * np.pi * (0.5 * z * x * x + w * x ** 3 / 6.0))
    A2 = np.abs(np.fft.fft(sig)) ** 2
    jlo, jhi = -M // 2 + 1, M // 2 - 1
    js = np.arange(jlo, jhi + 1)
    k = (js[:, None] - 1) * P + np.arange(P + 1)[None, :]
    vals = A2[k % L]
    wts = np.ones(P + 1); wts[0] = wts[-1] = 0.5
    return (vals * wts).sum(1) / P, jlo


def layer_cake(q, nbox):
    out = []
    for k in range(1, nbox + 1):
        idx = np.nonzero(q >= k)[0]
        if idx.size == 0:
            break
        st, wd = int(idx[0]), int(idx[-1] - idx[0] + 1)
        if out and out[-1][0] == st and out[-1][1] == wd:
            out[-1] = (st, wd, out[-1][2] + 1.0)
        else:
            out.append((st, wd, 1.0))
    return out


def build_template(z, w, nbox):
    if w == 0.0:
        width = int(math.floor(z + 1e-9)) + 1
        return Template(z, w, 0.5 * z + 0.5, [(0, width, float(nbox))], 1)
    S, j0 = true_profile(z, w)
    Smax = S.max(); SS = float(np.sum(S * S))
    first = int(np.argmax(S >= 1e-3 * Smax))
    last = len(S) - 1 - int(np.argmax(S[::-1] >= 1e-3 * Smax))
    Sc = S[first:last + 1]
    best, best_eta = None, -1.0
    for alpha in (1.0, 0.85, 0.7, 0.55, 0.4, 0.3):
        v = np.minimum(Sc / (alpha * Smax), 1.0)
        for off in (0.5, 0.3):
            q = np.clip(np.floor(nbox * v + off).astype(int), 0, nbox)
            boxes = layer_cake(q, nbox)
            if not boxes:
                continue
            K = np.zeros(len(Sc))
            for s, wd, a in boxes:
                K[s:s + wd] += a
            eta = float(np.sum(K * Sc) / math.sqrt(np.sum(K * K) * SS))
            if eta > best_eta + 1e-12:
                best_eta, best = eta, boxes
    smin = min(s for s, _, _ in best)
    best = [(s - smin, wd, a) for s, wd, a in best]
    jfirst = j0 + first + smin
    return Template(z, w, -jfirst + 0.5, best, 0, best_eta)


def fnv1a(h, data):
    for b in data:
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def template_hash(t):
    h = 1469598103934665603
    for s, wd, a in t.boxes:
        h = fnv1a(h, struct.pack("<iif", s, wd, a))
    return h


def bank_hash(templates):
    h = 1469598103934665603
    for t in templates:
        h = fnv1a(h, struct.pack("<Q", template_hash(t)))
        h = fnv1a(h, struct.pack("<i", t.is_pulscan))
    return h


class Bank:
    def __init__(self, templates, analytic_factor, nremoved=0):
        self.templates = templates
        self.analytic_factor = analytic_factor
        self.nremoved = nremoved
        self.trials_mode = 0
        self.trials = {}  # H -> (all, pul)
        self.npulscan = sum(t.is_pulscan for t in templates)
        self.hash = bank_hash(templates)

    def log_trials(self, t, H, N_h):
        if self.trials_mode == 1:
            return math.log(N_h * self.analytic_factor)
        two = 0 < self.npulscan < len(self.templates)
        a, p = self.trials[H]
        per_bin = max(p if t.is_pulscan else a, 1e-6)
        return math.log(N_h * per_bin) + (math.log(2.0) if two else 0.0)

    def sigma(self, y, t, H, N_h):
        if y <= 0.0:
            return 0.0
        return equivalent_gaussian_sigma(t.logp(y, H) + self.log_trials(t, H, N_h))


def build_template_bank(zmax, zstep, wmax, wstep, nbox):
    """User space |z_start| <= zmax (z at the START of the observation, as in v1), |w| <= wmax.
    Each (z_start, w) is represented internally by (|z_mid|, w), z_mid = z_start + w/2."""
    kz = zmax // zstep
    kw = wmax // wstep if wmax > 0 else 0
    ws = [0] + [k * wstep for k in range(-kw, kw + 1) if k != 0]
    templates, seen, removed = [], set(), 0
    for w in ws:
        for zm in sorted(set(abs(iz * zstep + 0.5 * w) for iz in range(-kz, kz + 1))):
            t = build_template(float(zm), float(w), nbox)
            key = tuple(t.boxes)
            if key in seen:
                removed += 1
                continue
            seen.add(key)
            templates.append(t)
    return Bank(templates, max(zmax / 6.95, 1.0) * (2 * kw + 1), removed)


def report_z_start(z_mid, w, zmax):
    """z at the start of the observation for template (z_mid, w): -w/2 +- z_mid, the one within zmax."""
    a, b = z_mid - 0.5 * w, -z_mid - 0.5 * w
    oka, okb = abs(a) <= zmax + 1e-6, abs(b) <= zmax + 1e-6
    if oka and not okb:
        return a
    if okb and not oka:
        return b
    return a if abs(a) <= abs(b) else b


def write_template_bank(filename, bank):
    with open(filename, "w") as f:
        f.write("# Jerk PULSCAN template bank\n# z_mid w rmid_offset is_pulscan nbox [start width weight]*nbox\n")
        f.write("jerk_pulscan_bank 2\n")
        for H in sorted(bank.trials):
            f.write("trials %d %.10g %.10g\n" % (H, bank.trials[H][0], bank.trials[H][1]))
        for t in bank.templates:
            f.write("%.6f %.6f %.9f %d %d" % (t.z, t.w, t.rmid_offset, t.is_pulscan, len(t.boxes)))
            for s, wd, a in t.boxes:
                f.write(" %d %d %.6f" % (s, wd, a))
            f.write("\n")


def read_template_bank(filename):
    templates, trials, v2, analytic = [], {}, False, None
    with open(filename) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("jerk_pulscan_bank"):
                v2 = True; continue
            if line.startswith("trials_factor"):
                analytic = float(line.split()[1]); continue
            if line.startswith("trials "):
                _, H, a, p = line.split(); trials[int(H)] = (float(a), float(p)); continue
            tok = line.split()
            z, w, rmid = float(tok[0]), float(tok[1]), float(tok[2])
            i = 3
            isp = int(tok[i]) if v2 else int(w == 0.0)
            i += 1 if v2 else 0
            nb = int(tok[i]); i += 1
            boxes = [(int(tok[i + 3 * k]), int(tok[i + 3 * k + 1]), float(np.float32(tok[i + 3 * k + 2]))) for k in range(nb)]
            templates.append(Template(z, w, rmid, boxes, isp))
    if not templates:
        sys.exit("No templates found in %s" % filename)
    bank = Bank(templates, analytic if analytic else float(len(templates)))
    bank.trials = trials
    if analytic is not None:
        bank.trials_mode = 1
    return bank


# --------------------------------------------------------------------------- #
#  Input / preprocessing                                                      #
# --------------------------------------------------------------------------- #

def read_tsamp(fftfile):
    inf = fftfile[:-4] + ".inf" if fftfile.endswith(".fft") else fftfile + ".inf"
    if not os.path.exists(inf):
        sys.exit("ERROR: could not open %s" % inf)
    with open(inf) as f:
        for line in f:
            if "Width of each time series bin (sec)" in line:
                return float(line.split("=")[1])
    sys.exit("Could not find the width of each time series bin in %s" % inf)


def _norm_rows(a):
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
    re, im = data[0::2], data[1::2]
    N = re.size
    nfull = N // chunk
    out_re = np.empty(N, dtype=np.float32); out_im = np.empty(N, dtype=np.float32)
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

def search_harmonic(X, templates, chunkwidth, Lmax, nchunks=None):
    """Per (template, chunk): max of the recursive-boxcar output and its index."""
    N_h = X.size
    Xp = np.zeros(N_h + Lmax + 1, dtype=np.float32)
    Xp[:N_h] = X
    if nchunks is None:
        nchunks = (N_h + chunkwidth - 1) // chunkwidth
    nt = len(templates)
    best_y = np.empty((nt, nchunks)); best_i = np.empty((nt, nchunks), dtype=np.int64)
    C = np.empty(chunkwidth + Lmax + 1)
    for c in range(nchunks):
        base = c * chunkwidth
        cw = min(chunkwidth, N_h - base)
        C[0] = 0.0
        np.cumsum(Xp[base:base + cw + Lmax].astype(np.float64), out=C[1:cw + Lmax + 1])
        for ti, t in enumerate(templates):
            y = np.zeros(cw)
            for s, wd, a in t.boxes:
                y += float(np.float32(a)) * (C[s + wd:s + wd + cw] - C[s:s + cw])
            mi = int(np.argmax(y))
            best_y[ti, c] = y[mi]; best_i[ti, c] = base + mi
    return best_y, best_i


# --------------------------------------------------------------------------- #
#  Trials calibration (same algorithm and cache as the C/CUDA versions)       #
# --------------------------------------------------------------------------- #

def cache_path():
    env = os.environ.get("JERK_PULSCAN_CACHE")
    if env:
        return env
    d = os.path.join(os.path.expanduser("~"), ".cache", "jerk_pulscan")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "trials_v3.txt")


def cache_key(bank, norm_chunk):
    return fnv1a(bank.hash, struct.pack("<q", norm_chunk))


def cache_load(bank, numharm, norm_chunk):
    key = cache_key(bank, norm_chunk)
    try:
        with open(cache_path()) as f:
            for line in f:
                h, H, a, p = line.split()
                if int(h, 16) == key and 1 <= int(H) <= numharm and int(H) not in bank.trials:
                    bank.trials[int(H)] = (float(a), float(p))
    except FileNotFoundError:
        pass


def mle_trials_per_bin(minlogp, group, chunkwidth):
    ng = len(minlogp) // group
    if ng < 4:
        return -1.0
    m = minlogp[:ng * group].reshape(ng, group).min(1)
    return -ng / np.sum(np.log1p(-np.exp(m))) / (group * chunkwidth)


def calibrate(bank, numharm, norm_chunk):
    print("Calibrating trials in Python (slow: prefer the C/CUDA binaries, which share this cache)...")
    rng = np.random.default_rng(0x5EED)
    raw = rng.standard_normal(2 * CAL_BINS).astype(np.float32)
    P = normalised_powers(raw, norm_chunk)
    Lmax = max(t.length for t in bank.templates)
    for H in range(1, numharm + 1):
        if H in bank.trials:
            continue
        X = harmonic_sum(P, H)
        nch = X.size // CAL_CHUNK
        by, _ = search_harmonic(X[:nch * CAL_CHUNK], bank.templates, CAL_CHUNK, Lmax, nch)
        lp = np.array([[t.logp(by[ti, c], H) for c in range(nch)] for ti, t in enumerate(bank.templates)])
        mall = lp.min(0)
        isp = np.array([t.is_pulscan for t in bank.templates], bool)
        mpul = lp[isp].min(0) if isp.any() else mall
        ta = max(mle_trials_per_bin(mall, g, CAL_CHUNK) for g in (1, 2, 4, 8, 16))
        tp = max(mle_trials_per_bin(mpul, g, CAL_CHUNK) for g in (1, 2, 4, 8, 16))
        bank.trials[H] = (ta * CAL_SAFETY, tp * CAL_SAFETY)
        with open(cache_path(), "a") as f:
            f.write("%016x %d %.10g %.10g\n" % (cache_key(bank, norm_chunk), H, *bank.trials[H]))


# --------------------------------------------------------------------------- #
#  Output                                                                     #
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
#  v3: coherent (r, z, w) refinement (mirrors jerk_refine.h)                  #
# --------------------------------------------------------------------------- #

def normalised_complex(data, chunk):
    re, im = data[0::2].copy(), data[1::2].copy()
    N = re.size
    nfull = N // chunk
    out = np.empty(N, dtype=np.complex128)
    for arr, part in ((re, 0), (im, 1)):
        o = np.empty(N, dtype=np.float32)
        if nfull:
            o[:nfull * chunk] = _norm_rows(arr[:nfull * chunk].reshape(nfull, chunk)).ravel()
        if nfull * chunk < N:
            o[nfull * chunk:] = _norm_rows(arr[nfull * chunk:][None, :])[0]
        if part == 0:
            out.real = o
        else:
            out.imag = o
    out[0] = 0.0
    return out


def _next_pow2(n):
    m = 64
    while m < n:
        m <<= 1
    return m


class _HBand:
    def __init__(self, Xc, h, r0, Rr, D):
        N = Xc.size
        half = h * Rr + h * D + 16.0
        k0 = max(int(math.floor(h * r0 - half)), 1)
        k1 = min(int(math.ceil(h * r0 + half)), N - 1)
        k1 = max(k1, k0 + 1)
        self.h, self.k0, self.J = h, k0, k1 - k0
        self.M = M = _next_pow2(self.J + int(math.ceil(2.0 * h * D)) + 64)
        j = np.arange(self.J)
        a = np.zeros(M, complex)
        a[:self.J] = Xc[k0:k1] * np.exp(1j * np.pi * j / M)
        self.y = np.fft.ifft(a) * M                       # y_m = sum_j a_j exp(+2 pi i j m / M)
        self.u = (np.arange(M) + 0.5) / M
        self.x = self.u - 0.5

    def cycles(self, r, z, w, s=0.0):
        h, x2 = self.h, self.x ** 2
        return (h * r - self.k0) * self.u + 0.5 * h * z * x2 + h * w * x2 * self.x / 6.0 + h * s * x2 * x2 / 24.0

    def power(self, r, z, w, s=0.0):
        S = np.mean(self.y * np.exp(-2j * np.pi * self.cycles(r, z, w, s)))
        return float(abs(S) ** 2)

    def norm(self, r, z, w, s=0.0):
        A = np.fft.fft(np.exp(2j * np.pi * self.cycles(r, z, w, s)))
        return float(np.sum(np.abs(A[:self.J]) ** 2) / self.M ** 2)


def refine_candidate(Xc, r0, H, zmax, wmax, fit_snap=False):
    from scipy.optimize import minimize
    D = 0.5 * (zmax + 0.5 * wmax) + 0.125 * wmax
    Rr = 0.5 * D + 40.0
    bands = [_HBand(Xc, h, r0, Rr, D) for h in range(1, H + 1)]
    fit = lambda p: sum(b.power(*p) for b in bands)
    zs = np.arange(-2 * (zmax // 2), 2 * (zmax // 2) + 1, 2.0)
    ws = np.arange(-20 * (wmax // 20), 20 * (wmax // 20) + 1, 20.0) if wmax > 0 else np.array([0.0])
    nr = int(4.0 * Rr) + 1
    rstart = math.floor(2.0 * (r0 - Rr)) / 2.0
    rgrid = rstart + 0.5 * np.arange(nr)
    best = (-1.0, r0, 0.0, 0.0)
    for z0 in zs:
        for w in ws:
            z = z0 + 0.5 * w          # grid over z_start, fit in z_mid
            acc = np.zeros(nr)
            for b in bands:
                g = np.zeros(2 * b.M, complex)
                g[:b.M] = b.y * np.exp(-2j * np.pi * (0.5 * b.h * z * b.x ** 2 + b.h * w * b.x ** 3 / 6.0))
                G = np.fft.fft(g) / b.M
                n = np.rint(2.0 * (b.h * rgrid - b.k0)).astype(int)
                ok = (n >= 0) & (n < 2 * b.M)
                acc[ok] += np.abs(G[n[ok]]) ** 2
            i = int(np.argmax(acc))
            if acc[i] > best[0]:
                best = (acc[i], rgrid[i], z, w)

    def nm(x0, step, n, maxiter):
        f = (lambda q: -fit(list(q) + [0.0] * (4 - n))) if n < 4 else (lambda q: -fit(q))
        simplex = np.array([x0[:n]] + [x0[:n] + np.eye(n)[d] * step[d] for d in range(n)])
        r = minimize(f, x0[:n], method="Nelder-Mead",
                     options=dict(initial_simplex=simplex, xatol=1e-7, fatol=1e-10, maxiter=maxiter)).x
        out = np.array(x0, float); out[:n] = r
        return out

    x0 = np.array([best[1], best[2], best[3], 0.0])
    for step in ((0.25, 1.0, 10.0), (0.05, 0.2, 2.0)):
        x0 = nm(x0, step, 3, 400)
    npar = 4 if fit_snap else 3
    if fit_snap:
        for step in ((0.05, 0.2, 2.0, 10.0), (0.02, 0.1, 1.0, 3.0)):
            x0 = nm(x0, step, 4, 800)
    P = sum(b.power(*x0) / max(b.norm(*x0), 1e-12) for b in bands)
    f0 = fit(x0)
    scale = P / f0 if f0 > 0 else 1.0
    hs = np.array([0.02, 0.1, 1.0, 10.0])
    Hm = np.zeros((npar, npar))
    E = np.eye(4)
    for i in range(npar):
        for j in range(i, npar):
            if i == j:
                e = E[i] * hs[i]
                Hm[i, i] = scale * (fit(x0 + e) - 2 * f0 + fit(x0 - e)) / hs[i] ** 2
            else:
                ei, ej = E[i] * hs[i], E[j] * hs[j]
                v = fit(x0 + ei + ej) - fit(x0 + ei - ej) - fit(x0 - ei + ej) + fit(x0 - ei - ej)
                Hm[i, j] = Hm[j, i] = scale * v / (4 * hs[i] * hs[j])
    try:
        cov = 2.0 * np.linalg.inv(-Hm)
    except np.linalg.LinAlgError:
        cov = np.full((npar, npar), np.nan)
    sig = equivalent_gaussian_sigma(log_gammaq(float(H), 0.5 * P))
    return x0, cov, P, sig


def physical(x, cov, T):
    """Start-of-observation r0, z0, w0, acceleration and jerk (with errors) from mid (r, z, w, s)."""
    c = SPEED_OF_LIGHT

    def ev(q):
        r, z, w, s = q
        r0 = r - 0.5 * z + 0.125 * w - s / 48.0
        z0 = z - 0.5 * w + 0.125 * s
        w0 = w - 0.5 * s
        return np.array([r0, z0, w0, c * z0 / (T * r0), c * (w0 / (T * T * r0) - z0 * z0 / (T * T * r0 * r0))])

    q = np.array(x, float)
    base = ev(q)
    n = cov.shape[0]
    hs = [1e-3, 1e-3, 1e-2, 1e-2]
    J = np.zeros((5, n))
    for k in range(n):
        e = np.zeros(4); e[k] = hs[k]
        J[:, k] = (ev(q + e) - ev(q - e)) / (2 * hs[k])
    err = np.sqrt(np.maximum(np.einsum("ik,kl,il->i", J, cov, J), 0))
    return base, err


def refine_and_write(filename, cands, nrefine, Xc, zmax, wmax, T, fit_snap=False):
    D = 0.5 * (zmax + 0.5 * wmax) + 0.125 * wmax
    Rr = 0.5 * D + 40.0
    picks = []
    for c in cands:  # already sorted by sigma
        if len(picks) >= nrefine:
            break
        if all(abs(c["r"] - p["r"]) >= Rr for p in picks):
            picks.append(c)
    with open(filename, "w") as f:
        f.write("# Jerk PULSCAN v%s coherent refinement. Errors are 1-sigma (from the curvature of the coherent power, full covariance).\n" % VERSION)
        f.write("# frequency, z (= fdot T^2), w (= fddot T^3), fdot, fddot, acceleration and jerk are at the START of the observation;\n")
        f.write("# rbin_mid is the mid-observation Fourier bin (same reference as the .jpulscand rbin). snap = fdddot T^4 only with -refinesnap.\n")
        f.write("# acceleration = c*fdot/f ; jerk = d(acceleration)/dt = c*(fddot/f - fdot^2/f^2) ; coh_power summed over 'harm' harmonics (noise mean 2*harm)\n")
        f.write("%10s %10s %10s %16s %10s %13s %12s %10s %11s %10s %11s %10s %14s %11s %14s %11s %14s %11s %14s %11s %10s %10s %9s %5s %6s %12s %10s\n" % (
            "sigma", "coh_power", "coh_sigma", "frequency_hz", "freq_err", "period_ms", "rbin_mid", "rbin_err",
            "z", "z_err", "w", "w_err", "accel_m_s2", "accel_err", "jerk_m_s3", "jerk_err",
            "fdot_hz_s", "fdot_err", "fddot_hz_s2", "fddot_err", "z_incoh", "w_incoh", "rbin_inc", "harm", "tmpl", "snap", "snap_err"))
        for c in picks:
            x, cov, P, sig = refine_candidate(Xc, c["r"], c["harmonic"], zmax, wmax, fit_snap)
            n = cov.shape[0]
            er = math.sqrt(cov[0, 0]) if cov[0, 0] > 0 else float("nan")
            es = math.sqrt(cov[3, 3]) if n == 4 and cov[3, 3] > 0 else float("nan")
            v, e = physical(x, cov, T)
            fr, efr = v[0] / T, e[0] / T
            f.write("%10.4f %10.3f %10.4f %16.9f %10.3e %13.9f %12.3f %10.3e %11.4f %10.3e %11.3f %10.3e %14.6f %11.4e %14.6e %11.4e %14.6e %11.4e %14.6e %11.4e %10.1f %10.1f %9.2f %5d %6d %12.3f %10.3e\n" % (
                c["sigma"], P, sig, fr, efr, 1000.0 / fr, x[0], er, v[1], e[1], v[2], e[2], v[3], e[3], v[4], e[4],
                v[1] / T ** 2, e[1] / T ** 2, v[2] / T ** 3, e[2] / T ** 3, c["z"], c["w"], c["r"], c["harmonic"], c["template"],
                x[3], es))
    return len(picks)


def output_filename(fftfile, zmax, wmax, numharm, nbox, tag):
    base = fftfile[:-4] if fftfile.endswith(".fft") else fftfile
    return "%s_JERK_ZMAX_%d_WMAX_%d_NUMHARM_%d_NBOX_%d_%s.jpulscand" % (base, zmax, wmax, numharm, nbox, tag)


def write_candidates(filename, cands, T):
    cands.sort(key=lambda c: (-c["sigma"], c["r"], c["template"], c["harmonic"]))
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
    ap = argparse.ArgumentParser(description="Jerk PULSCAN v%s (Python reference): recursive boxcar jerk search" % VERSION)
    ap.add_argument("file", help="input .fft file (with matching .inf)")
    ap.add_argument("-zmax", type=int, default=200)
    ap.add_argument("-zstep", type=int, default=2)
    ap.add_argument("-wmax", type=int, default=600)
    ap.add_argument("-wstep", type=int, default=20)
    ap.add_argument("-nbox", type=int, default=4)
    ap.add_argument("-numharm", type=int, default=1)
    ap.add_argument("-sigma", type=float, default=2.0)
    ap.add_argument("-chunkwidth", type=int, default=32768)
    ap.add_argument("-normalizechunkwidth", type=int, default=None)
    ap.add_argument("-trials", choices=("calib", "pulscan"), default="calib")
    ap.add_argument("-recalibrate", action="store_true")
    ap.add_argument("-refine", type=int, default=50, help="coherently refine the N best candidate clusters (0 = off)")
    ap.add_argument("-refinesnap", action="store_true", help="also fit the 4th phase derivative in the refinement")
    ap.add_argument("-templates", default=None)
    ap.add_argument("-dumptemplates", default=None)
    ap.add_argument("-ncpus", type=int, default=1, help="ignored (C/GPU compatibility)")
    args = ap.parse_args()
    for name in ("zstep", "wstep", "nbox", "chunkwidth"):
        if getattr(args, name) < 1:
            sys.exit("ERROR: -%s must be >= 1" % name)
    if args.zmax < 0 or args.wmax < 0:
        sys.exit("ERROR: -zmax and -wmax must be >= 0")
    if not 1 <= args.numharm <= 16:
        sys.exit("ERROR: -numharm must be between 1 and 16")

    t_prog = time.time()
    norm_chunk = args.normalizechunkwidth if args.normalizechunkwidth else args.zmax * 30
    if norm_chunk < 1:
        norm_chunk = 6000

    t0 = time.time()
    bank = read_template_bank(args.templates) if args.templates else \
        build_template_bank(args.zmax, args.zstep, args.wmax, args.wstep, args.nbox)
    if args.trials == "pulscan":
        bank.trials_mode = 1
    nboxes = sum(len(t.boxes) for t in bank.templates)
    Lmax = max(t.length for t in bank.templates)
    print("Template bank:              %d templates (%d PULSCAN boxcars, %d duplicates removed), %d boxcars, max kernel length %d bins"
          % (len(bank.templates), bank.npulscan, bank.nremoved, nboxes, Lmax))
    print("Building templates took    %f seconds" % (time.time() - t0))
    if bank.trials_mode == 0:
        if args.recalibrate:
            bank.trials = {}
        else:
            cache_load(bank, args.numharm, norm_chunk)
        if any(H not in bank.trials for H in range(1, args.numharm + 1)):
            calibrate(bank, args.numharm, norm_chunk)
        for H in range(1, args.numharm + 1):
            print("Trials per bin, harmonic %2d: all templates %.2f, PULSCAN templates %.2f" % (H, *bank.trials[H]))
    if args.dumptemplates:
        write_template_bank(args.dumptemplates, bank)
        print("Templates written to %s" % args.dumptemplates)
        return

    tsamp = read_tsamp(args.file)
    data = np.fromfile(args.file, dtype=np.float32)
    if data.size % 2 or data.size == 0:
        sys.exit("Data file is empty or does not contain an even number of floats")
    N = data.size // 2
    T = N * tsamp * 2.0
    P = normalised_powers(data, norm_chunk)
    Xc = normalised_complex(data, norm_chunk) if args.refine > 0 else None
    del data

    cands = []
    print("------------- Beginning Search -------------")
    for H in range(1, args.numharm + 1):
        X = harmonic_sum(P, H)
        N_h = X.size
        t0 = time.time()
        best_y, best_i = search_harmonic(X, bank.templates, args.chunkwidth, Lmax)
        print("Searching (harmonic %d) took %f seconds" % (H, time.time() - t0))
        for ti, t in enumerate(bank.templates):
            # screening threshold by bisection on y (as the C version)
            D = 0.5 * H * (H + 1)
            lo, hi = 0.0, max(2.0 * D * t.s1, 1.0)
            g = 0
            while bank.sigma(hi, t, H, N_h) < args.sigma and g < 200:
                lo, hi = hi, hi * 1.5; g += 1
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if bank.sigma(mid, t, H, N_h) < args.sigma:
                    lo = mid
                else:
                    hi = mid
            for c in np.nonzero(best_y[ti] >= lo)[0]:
                y = float(best_y[ti, c])
                sig = bank.sigma(y, t, H, N_h)
                if sig <= args.sigma:
                    continue
                idx = int(best_i[ti, c])
                cands.append(dict(sigma=sig, power=y * t.s1 / t.s2, r=idx + t.rmid_offset, index=idx,
                                  z=report_z_start(t.z, t.w, args.zmax), w=t.w, harmonic=H, template=ti))

    out = output_filename(args.file, args.zmax, args.wmax, args.numharm, args.nbox, "py")
    write_candidates(out, cands, T)
    if Xc is not None:
        t0 = time.time()
        n = refine_and_write(out[:-10] + ".jrefined", cands, args.refine, Xc, args.zmax, args.wmax, T, args.refinesnap)
        print("Coherent refinement of %d candidate(s) took %f seconds" % (n, time.time() - t0))
    print("--------------------------------------------")
    print("Total time spent was       %f seconds" % (time.time() - t_prog))
    print("%d candidates written to %s" % (len(cands), out))


if __name__ == "__main__":
    main()
