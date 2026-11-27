#!/usr/bin/env python3
"""Validation of the v3 coherent refinement (r, z, w, acceleration, jerk and their errors).

Part A - polynomial chirps (sinusoids, 1 harmonic): signal strengths AMPS, 30 signals each,
         z_mid ~ U(-200, 200), w ~ U(-600, 600).
Part B - binary pulsars: 4 equal harmonics, circular orbit with a true Roemer delay
         phase = f0 * (t - x sin(Omega t + phi)), so the phase is not a cubic. Truth at
         mid-observation: a = c fdot/f, j = c (fddot/f - fdot^2/f^2) from the exact orbit.
Each file is searched with the given binary (-refine on), refined rows are matched to the
truth by frequency, and errors / pulls are reported.

Usage: val_v3.py JERK_BINARY WORKDIR out_prefix
"""
import glob, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
C = 299792458.0
NT, TSAMP, CHUNK = 1 << 22, 6.4e-5, 32768
T = NT * TSAMP
ENV = dict(os.environ, OMP_PROC_BIND="close", OMP_PLACES="threads")


def write_fft(base, x):
    X = np.fft.rfft(x)
    out = np.empty(NT, dtype=np.float32)
    out[0::2] = X.real[:NT // 2]; out[1::2] = X.imag[:NT // 2]; out[1] = X.real[NT // 2]
    out.tofile(base + ".fft")
    with open(base + ".inf", "w") as f:
        f.write(" Number of bins in the time series      =  %d\n Width of each time series bin (sec)    =  %.10g\n" % (NT, TSAMP))


def run_and_read(binary, base, args):
    for f in glob.glob(base + "_JERK*"): os.remove(f)
    subprocess.run([binary, base + ".fft", "-ncpus", "8", "-sigma", "4"] + args, capture_output=True, check=True, env=ENV)
    rf = glob.glob(base + "_JERK*.jrefined")[0]
    with open(rf) as f:
        line = f.readline()
        while line.startswith("#"):
            line = f.readline()
        names = line.split()
        d = np.atleast_1d(np.genfromtxt(f, names=names))
    for f in glob.glob(base + "_JERK*"): os.remove(f)
    return d


def match(d, rtrue, tol):
    if d.size == 0: return None
    j = int(np.argmin(np.abs(d["rbin_mid"] - rtrue)))
    return d[j] if abs(d["rbin_mid"][j] - rtrue) < tol else None


def main():
    binary, work, prefix = sys.argv[1:4]
    os.makedirs(work, exist_ok=True)
    rng = np.random.default_rng(31337)
    u = (np.arange(NT) + 0.5) / NT
    t = u * T
    linesA, linesB = [], []
    # ---------------- Part A ----------------
    for amp in (120, 200, 400):
        base = os.path.join(work, f"polyA{amp}")
        x = rng.standard_normal(NT)
        A = np.sqrt(2.0 * amp / NT)
        truth = []
        for k in range(30):
            zs, w = rng.uniform(-200, 200), rng.uniform(-600, 600)   # user space: |z_start| <= 200
            zm = zs + 0.5 * w
            rmid = (2 * k + 2) * CHUNK + 10000 + rng.uniform(0, 1)
            xx = u - 0.5
            cyc = rmid * u + 0.5 * zm * xx * xx + w * xx ** 3 / 6.0
            x += A * np.cos(2 * np.pi * cyc + rng.uniform(0, 2 * np.pi))
            truth.append((rmid, zm - 0.5 * w, w))   # z at the START of the observation (reported convention)
        write_fft(base, x); del x
        d = run_and_read(binary, base, ["-refine", "40"])
        os.remove(base + ".fft")
        for rmid, zm, w in truth:
            m = match(d, rmid, 3.0)
            linesA.append((amp, rmid, zm, w) + ((m["rbin_mid"], m["rbin_err"], m["z"], m["z_err"], m["w"], m["w_err"], m["coh_sigma"])
                                                 if m is not None else (np.nan,) * 7))
        print(f"part A amp {amp} done", flush=True)
    # ---------------- Part B ----------------
    # 4-harmonic pulsars: the 4th harmonic must stay below Nyquist (N/2 bins = 2.1M), so the
    # fundamentals sit in chunks 1..15 (r < 0.51M); two files of 15 binaries.
    for fb in range(2):
        base = os.path.join(work, f"binaryB{fb}")
        x = rng.standard_normal(NT)
        A = np.sqrt(2.0 * 120 / NT)
        truth = []
        for k in range(15):
            Pb = rng.uniform(2400, 5400)
            Om = 2 * np.pi / Pb
            phi = rng.uniform(0, 2 * np.pi)
            f0 = ((k + 1) * CHUNK + 10000 + rng.uniform(0, 1)) / T
            xls = min(190.0 / (f0 * Om ** 2 * T ** 2), 550.0 / (f0 * Om ** 3 * T ** 3)) * rng.uniform(0.3, 1.0)
            ph = f0 * (t - xls * np.sin(Om * t + phi))          # cycles (Roemer delay)
            p0 = rng.uniform(0, 1)
            for h in range(1, 5):
                x += A * np.cos(2 * np.pi * h * (ph + p0))
            fmid = f0 * (1 - xls * Om * np.cos(Om * T / 2 + phi))
            t0 = 0.0                                              # truth at the START of the observation
            fs = f0 * (1 - xls * Om * np.cos(Om * t0 + phi))
            fd = f0 * xls * Om ** 2 * np.sin(Om * t0 + phi)
            fdd = f0 * xls * Om ** 3 * np.cos(Om * t0 + phi)
            truth.append((fmid * T, fd * T * T, fdd * T ** 3, C * fd / fs, C * (fdd / fs - fd * fd / (fs * fs)), Pb, xls))
        write_fft(base, x); del x
        dd = {"cubic": run_and_read(binary, base, ["-numharm", "4", "-refine", "80"]),
              "snap": run_and_read(binary, base, ["-numharm", "4", "-refine", "80", "-refinesnap"])}
        os.remove(base + ".fft")
        for mode, d in dd.items():
            for rm, zm, wm, acc, jerk, Pb, xls in truth:
                m = match(d, rm, 3.0)
                linesB.append((0 if mode == "cubic" else 1, rm, zm, wm, acc, jerk, Pb, xls) +
                              ((m["rbin_mid"], m["z"], m["z_err"], m["w"], m["w_err"], m["accel_m_s2"], m["accel_err"],
                                m["jerk_m_s3"], m["jerk_err"], m["harm"], m["coh_sigma"]) if m is not None else (np.nan,) * 11))
        print(f"part B file {fb} done", flush=True)
    np.savetxt(prefix + "_partA.txt", np.array(linesA), header="amp rmid z_true w_true r z z_err w w_err (dropped r_err col order: r r_err z z_err w w_err coh_sigma)")
    np.savetxt(prefix + "_partB.txt", np.array(linesB), header="mode(0=cubic,1=snap) r_true z_true w_true acc_true jerk_true Pb x r z z_err w w_err acc acc_err jerk jerk_err harm coh_sigma")
    # ---------------- summary ----------------
    a = np.array(linesA)
    for amp in (120, 200, 400):
        s = a[a[:, 0] == amp]
        found = ~np.isnan(s[:, 4])
        ok = found & (np.abs(s[:, 6] - s[:, 2]) < 2) & (np.abs(s[:, 8] - s[:, 3]) < 10)
        pz = (s[ok, 6] - s[ok, 2]) / s[ok, 7]; pw = (s[ok, 8] - s[ok, 3]) / s[ok, 9]; pr = (s[ok, 4] - s[ok, 1]) / s[ok, 5]
        print(f"A amp {amp}: refined {found.sum()}/30, correct (z,w) {ok.sum()}/30, median |dz| {np.median(abs(s[ok,6]-s[ok,2])):.3f} "
              f"|dw| {np.median(abs(s[ok,8]-s[ok,3])):.2f} |dr| {np.median(abs(s[ok,4]-s[ok,1])):.3f}; pull std z {pz.std():.2f} w {pw.std():.2f} r {pr.std():.2f}; "
              f"median coh sigma {np.median(s[found,10]):.1f}")
    bb = np.array(linesB)
    for mode in (0, 1):
        b = bb[bb[:, 0] == mode][:, 1:]
        found = ~np.isnan(b[:, 7])
        pa = (b[found, 12] - b[found, 3]) / b[found, 13]; pj = (b[found, 14] - b[found, 4]) / b[found, 15]
        ra = np.abs(b[found, 12] - b[found, 3]) / np.abs(b[found, 3]); rj = np.abs(b[found, 14] - b[found, 4]) / np.abs(b[found, 4])
        print(f"B binaries ({'cubic' if mode == 0 else 'snap'} fit): refined {found.sum()}/30; median |acc err| {np.median(np.abs(b[found,12]-b[found,3])):.3f} m/s^2 "
              f"(rel {np.median(ra):.2e}); median rel |jerk err| {np.median(rj):.2e}; pull acc mean {pa.mean():+.2f} std {pa.std():.2f}, "
              f"jerk mean {pj.mean():+.2f} std {pj.std():.2f}; median |acc| {np.median(np.abs(b[found,3])):.1f} m/s^2, |jerk| {np.median(np.abs(b[found,4])):.3f} m/s^3")


if __name__ == "__main__":
    main()
