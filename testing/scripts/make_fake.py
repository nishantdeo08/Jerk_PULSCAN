#!/usr/bin/env python3
"""Make a PRESTO-style .fft/.inf pair: white Gaussian noise + injected signals with
known r0, z, w (frequency drift r(u) = r0 + z u + (w/2) u^2, u = t/T).

  phase(t) = 2*pi*(f0 t + fdot t^2/2 + fddot t^3/6),  z = fdot T^2,  w = fddot T^3

Each injection is a sinusoid (amp) or, with --nharm > 1, a narrow pulse made of nharm
equal-amplitude harmonics.

Usage:
  make_fake.py out_base --nt 4194304 --tsamp 6.4e-5 --seed 1 [--inj inj.txt] [--amp-power P]
inj.txt columns: r0 z w   (one injection per line; r0 = Fourier bin at t = 0)
--amp-power: total (unspread) normalised signal power per harmonic in PULSCAN units
(noise bins have mean 2), i.e. the power a z=w=0 signal would put in its bin.
Writes the injection table (incl. r_mid = r0 + z/2 + w/8) to out_base.truth
"""
import argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--nt", type=int, default=1 << 22)
    ap.add_argument("--tsamp", type=float, default=6.4e-5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--inj", default=None)
    ap.add_argument("--amp-power", type=float, default=300.0)
    ap.add_argument("--nharm", type=int, default=1)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    N = a.nt
    T = N * a.tsamp
    x = rng.standard_normal(N)
    u = (np.arange(N) + 0.5) / N  # sample-centred
    truth = []
    if a.inj:
        inj = np.atleast_2d(np.loadtxt(a.inj))
        # Fourier amplitude of A*cos is N*A/2; noise re/im variance N/2 -> PULSCAN power = N A^2 / 2
        A = np.sqrt(2.0 * a.amp_power / N)
        for r0, z, w in inj:
            # cycles = r0 u + z u^2/2 + w u^3/6  (since phase = 2 pi * integral of r(u) du)
            cyc = r0 * u + 0.5 * z * u * u + (w / 6.0) * u ** 3
            ph0 = rng.uniform(0, 1)
            for h in range(1, a.nharm + 1):
                x += A * np.cos(2 * np.pi * (h * cyc + ph0))
            truth.append((r0, z, w, r0 + 0.5 * z + w / 8.0))
    X = np.fft.rfft(x)
    out = np.empty(N, dtype=np.float32)          # N/2 complex values, PRESTO packing
    out[0::2] = X.real[:N // 2]
    out[1::2] = X.imag[:N // 2]
    out[1] = X.real[N // 2]                      # Nyquist packed into bin 0 imag
    out.tofile(a.out + ".fft")
    with open(a.out + ".inf", "w") as f:
        f.write(" Data file name without suffix          =  %s\n" % a.out)
        f.write(" Number of bins in the time series      =  %d\n" % N)
        f.write(" Width of each time series bin (sec)    =  %.10g\n" % a.tsamp)
    with open(a.out + ".truth", "w") as f:
        f.write("# r0 z w r_mid  (T = %.6f s, amp_power = %g, nharm = %d)\n" % (T, a.amp_power, a.nharm))
        for t in truth:
            f.write("%.6f %.3f %.3f %.6f\n" % t)


if __name__ == "__main__":
    main()
