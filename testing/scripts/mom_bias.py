"""Emulate PULSCAN-GPU median-of-medians (groups of 4, drop min/max, mean of middle 2,
5 levels over 4096 values -> 1) and compare with the true median / MAD on Gaussian noise."""
import numpy as np
rng = np.random.default_rng(1)
def mom(a):  # a: (..., 4096), same strided grouping as the kernel: (l, l+up, l+2up, l+3up)
    a = a.copy()
    up = 1024
    while up > 0:
        g = np.stack([a[..., :up], a[..., up:2*up], a[..., 2*up:3*up], a[..., 3*up:4*up]], -1)
        a = (g.sum(-1) - g.min(-1) - g.max(-1)) * 0.5
        up //= 4
    return a[..., 0]
x = rng.standard_normal((2000, 4096)).astype(np.float32)
m = mom(x); mad_m = mom(np.abs(x - m[:, None])) * 1.4826
mt = np.median(x, 1); mad_t = np.median(np.abs(x - mt[:, None]), 1) * 1.4826
print("median-of-medians: median %.4f  sigma-est %.4f +- %.4f" % (m.mean(), mad_m.mean(), mad_m.std()))
print("true median/MAD  : median %.4f  sigma-est %.4f +- %.4f" % (mt.mean(), mad_t.mean(), mad_t.std()))
print("=> mean normalised power (expect 2.0): MoM %.4f, true %.4f" % (2/np.mean(mad_m**2) , 2/np.mean(mad_t**2)))
