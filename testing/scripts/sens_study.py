#!/usr/bin/env python3
"""Sensitivity study: Jerk PULSCAN vs standard PULSCAN by (acceleration, jerk) regime.

Grid (z at the START of the observation, as -zmax is defined; random signs, small jitter):
    |z_start| in {0, 100, 200}  (acceleration: zero, intermediate, significant)
    |w|       in {0, 300, 600}  (jerk:         zero, intermediate, significant)
For every cell and every signal strength in AMPS, one synthetic file with 30 sinusoids
(one per even chunk) is generated and searched by
    jerk    jerk_pulscan_gpu -cpunorm 1 -refine 0 (bank with calibrated trials, -sigma 0)
    pulscan pulscan.c -zmax 200 (CPU, same median/MAD normalisation)
For each injection the best harmonic-1 candidate within 0.6*span + 10 bins of the true
mid-observation frequency is recorded (sigma, z, w, rbin).

Usage: sens_study.py V2_GPU PULSCAN_BIN WORKDIR out.csv
"""
import csv, glob, json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NT, CHUNK = 1 << 22, 32768
ZLEV = {"0": (0, 5), "100": (100, 5), "200": (195, 5)}       # centre, half-width of jitter
WLEV = {"0": (0, 15), "300": (300, 15), "600": (585, 15)}
AMPS = [30, 45, 70, 100, 150, 220, 330, 500, 750]
ENV = dict(os.environ, OMP_PROC_BIND="close", OMP_PLACES="threads")


def span(zm, w):
    x = np.linspace(-0.5, 0.5, 2001)
    r = zm * x + 0.5 * w * x * x
    return r.max() - r.min()


def main():
    v2, pul, work, outcsv = sys.argv[1:5]
    os.makedirs(work, exist_ok=True)
    bank = os.path.join(work, "bank_v2_cpunorm.txt")
    subprocess.run([v2, "x.fft", "-cpunorm", "1", "-dumptemplates", bank], capture_output=True, check=True, env=ENV)
    rows = []
    partial = outcsv + ".partial"          # resumable: one JSON row per line
    done = set()
    if os.path.exists(partial):
        for line in open(partial):
            r = json.loads(line); rows.append(r); done.add((r["zcell"], r["wcell"], r["amp"]))
    rng = np.random.default_rng(2026)
    seed = 5000
    for zl, (zc, zj) in ZLEV.items():
        for wl, (wc, wj) in WLEV.items():
            for amp in AMPS:
                seed += 1
                base = os.path.join(work, f"z{zl}_w{wl}_a{amp}")
                inj, meta = [], []
                for k in range(30):
                    zs = (zc + rng.uniform(-zj, zj)) * rng.choice([-1, 1])
                    w = (wc + rng.uniform(-wj, wj)) * rng.choice([-1, 1])
                    r0 = (2 * k + 2) * CHUNK + 10000 + rng.uniform(0, 1)
                    inj.append((r0, zs, w))                # make_fake takes start-of-observation z
                    meta.append((zs + 0.5 * w, w))         # mid-observation z (for the span)
                if (zl, wl, amp) in done:          # already measured before an interruption
                    continue
                np.savetxt(base + ".injin", inj)
                subprocess.run([sys.executable, "-I", os.path.join(HERE, "make_fake.py"), base, "--nt", str(NT),
                                "--seed", str(seed), "--inj", base + ".injin", "--amp-power", str(amp)], check=True)
                truth = np.loadtxt(base + ".truth")
                # v2
                for f in glob.glob(base + "_JERK*"): os.remove(f)
                subprocess.run([v2, base + ".fft", "-cpunorm", "1", "-ncpus", "8", "-sigma", "0.0", "-refine", "0", "-templates", bank],
                               capture_output=True, check=True, env=ENV)
                cf = glob.glob(base + "_JERK*")[0]
                dv = np.atleast_1d(np.genfromtxt(cf, names=True)); os.remove(cf)
                dv = dv[dv["harmonic"] == 1]
                # PULSCAN
                for f in glob.glob(base + "_ZMAX*"): os.remove(f)
                subprocess.run([pul, base + ".fft", "-zmax", "200", "-ncpus", "8", "-sigma", "0.0"],
                               capture_output=True, check=True, env=ENV, cwd=work)
                pf = glob.glob(base + "_ZMAX*")
                dp = np.atleast_1d(np.genfromtxt(pf[0], names=True)) if pf else None
                for f in pf: os.remove(f)
                if dp is not None:
                    dp = dp[dp["harmonic"] == 1]
                for (r0, z0, w, rmid), (zm, _) in zip(truth, meta):
                    win = 0.6 * span(zm, w) + 10
                    rec = dict(zcell=zl, wcell=wl, amp=amp, z_start=z0, z_mid=zm, w=w, rmid=rmid, span=span(zm, w))
                    sel = np.where(np.abs(dv["rbin"] - rmid) <= win)[0]
                    if sel.size:
                        i = sel[np.argmax(dv["sigma"][sel])]
                        rec.update(v2_sigma=float(dv["sigma"][i]), v2_z=float(dv["z"][i]), v2_w=float(dv["w"][i]),
                                   v2_rerr=float(dv["rbin"][i] - rmid))
                    else:
                        rec.update(v2_sigma=0.0, v2_z=np.nan, v2_w=np.nan, v2_rerr=np.nan)
                    ps = 0.0
                    if dp is not None and dp.size:
                        sel = np.where(np.abs(dp["rbin"] - rmid) <= win + 2)[0]
                        if sel.size:
                            ps = float(dp["sigma"][sel].max())
                    rec["pulscan_sigma"] = ps
                    rows.append(rec)
                    with open(partial, "a") as pf:
                        pf.write(json.dumps({k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in rec.items()}) + "\n")
                for ext in (".fft",):
                    os.remove(base + ext)
                print(f"z{zl} w{wl} amp {amp} done", flush=True)
    with open(outcsv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    main()
