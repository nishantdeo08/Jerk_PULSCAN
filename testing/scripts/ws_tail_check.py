#!/usr/bin/env python3
"""Accuracy of the Welch-Satterthwaite (WS) tail used by Jerk PULSCAN.

Under noise y = sum_d K_d X_d, X_d ~ chi2 with 2D dof (D = H(H+1)/2). Grouping bins by
weight a: y = sum_a a * Gamma(D*n_a, scale 2). Its exact tail is evaluated with the
Lugannani-Rice saddlepoint formula (relative error << 1% in the far tail) and compared to
WS: y ~ c chi2_nu, c = S2/S1, nu = 2 D S1^2/S2.
Reports, for each template, the trials-corrected sigma the code would print (WS) versus
the saddlepoint one, at the y where WS gives corrected sigma = 3, 6 and 9.

Usage: ws_tail_check.py bank.txt [H] [num_trials]
"""
import sys
import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaincc, gammaln
from scipy.stats import norm, chi2


def load_bank(fn):
    out = []
    for l in open(fn):
        if l[0] in "#t":
            continue
        t = l.split()
        nb = int(t[3])
        K = {}
        L = 0
        boxes = [(int(t[4 + 3 * k]), int(t[5 + 3 * k]), float(t[6 + 3 * k])) for k in range(nb)]
        L = max(s + w for s, w, _ in boxes)
        Kv = np.zeros(L)
        for s, w, a in boxes:
            Kv[s:s + w] += a
        vals, cnt = np.unique(Kv[Kv > 0], return_counts=True)
        out.append((float(t[0]), float(t[1]), vals, cnt))
    return out


def logsf_lr(y, a, n, D):
    """Lugannani-Rice log P(Y > y), Y = sum a_i * Gamma(D n_i, 2)."""
    k = D * n
    K = lambda s: -np.sum(k * np.log1p(-2 * a * s))
    K1 = lambda s: np.sum(2 * a * k / (1 - 2 * a * s))
    K2 = lambda s: np.sum(4 * a * a * k / (1 - 2 * a * s) ** 2)
    smax = 1.0 / (2 * a.max())
    mean = K1(0.0)
    if y <= mean * 1.0001:
        return np.log(0.5)  # not in the tail we care about
    s = brentq(lambda s: K1(s) - y, 0.0, smax * (1 - 1e-15), xtol=1e-300, rtol=1e-15, maxiter=500)
    wv = np.sign(s) * np.sqrt(2 * (s * y - K(s)))
    uv = s * np.sqrt(K2(s))
    # log of Q(w) + phi(w) (1/u - 1/w)
    lq = norm.logsf(wv)
    corr = norm.logpdf(wv) + np.log(abs(1 / uv - 1 / wv))
    sign = np.sign(1 / uv - 1 / wv)
    return np.logaddexp(lq, corr) if sign > 0 else lq + np.log1p(-np.exp(corr - lq))


def logsf_ws(y, a, n, D):
    S1 = np.sum(a * n); S2 = np.sum(a * a * n)
    c = S2 / S1; nu = 2 * D * S1 * S1 / S2
    return chi2.logsf(y / c, nu)


def corrected_sigma(lp, ntr):
    lp = lp + np.log(ntr)
    return 0.0 if lp >= np.log(0.5) else -norm.ppf(np.exp(lp)) if lp > -700 else np.sqrt(-2 * lp)


def main():
    bank = load_bank(sys.argv[1])
    H = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    ntr = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0e6 * 1755.0
    D = 0.5 * H * (H + 1)
    # sanity check of the saddlepoint against an exact single-weight case
    a1, n1 = np.array([1.0]), np.array([101])
    for y in (300, 400, 500):
        ex = chi2.logsf(y, 2 * D * 101)
        print(f"  LR self-check single boxcar, y={y}: LR {logsf_lr(y, a1, n1, D):.5f}  exact {ex:.5f}")
    rng = np.random.default_rng(0)
    pick = rng.choice(len(bank), size=min(400, len(bank)), replace=False)
    res = {3: [], 6: [], 9: []}
    worst = {3: None, 6: None, 9: None}
    for i in pick:
        z, w, a, n = bank[i]
        if len(a) == 1 and a[0] == 1.0:
            continue  # plain boxcar: WS is exact
        for target in res:
            # y such that WS corrected sigma = target
            f = lambda y: corrected_sigma(logsf_ws(y, a, n, D), ntr) - target
            m = 2 * D * np.sum(a * n)
            hi = m
            while f(hi) < 0: hi *= 1.3
            y = brentq(f, m * 1.0001, hi, rtol=1e-12)
            s_lr = corrected_sigma(logsf_lr(y, a, n, D), ntr)
            res[target].append(s_lr - target)
            if worst[target] is None or abs(s_lr - target) > abs(worst[target][0]):
                worst[target] = (s_lr - target, z, w, a.tolist(), n.tolist())
    print(f"H={H}, num_trials={ntr:.3g}, {len(res[3])} weighted templates")
    for t in res:
        d = np.array(res[t])
        print(f"  WS sigma = {t}: saddlepoint - WS  mean {d.mean():+.3f}  min {d.min():+.3f}  max {d.max():+.3f}   worst z={worst[t][1]:.0f} w={worst[t][2]:.0f}")


if __name__ == "__main__":
    main()
