#!/usr/bin/env python3
"""Injection-recovery comparison: Jerk PULSCAN v1 vs v2 vs PULSCAN.

Two signal sets (30 sinusoids per file, one per even chunk, amp-power AMP):
  set A ("v1set"): z_start ~ U(-200, 200), w ~ U(-600, 600)   (the v1 report's set; same seeds)
  set B ("zmid"):  z_mid   ~ U(-200, 200), w ~ U(-600, 600)   (fdot at mid-observation)
Configurations (all GPU, -cpunorm 1, -sigma 0):
  v1_nb4         v1 binary, default bank; sigma recomputed with the saddlepoint tail (honest)
  v1_nb4_printed v1 as printed (Welch-Satterthwaite)
  v2_nb4, v2_nb8 v2 binary (printed sigma is the saddlepoint + calibrated trials)
  pulscan        v2 -wmax 0 -trials pulscan  (= PULSCAN's own statistic, zmax/6.95 trials)
  pulscan_cal    v2 -wmax 0                  (PULSCAN boxcars, calibrated trials)
For every injection: best harmonic-1 sigma within 0.6*span + 10 bins of the true r_mid,
plus the recovered z, w and rbin error of that candidate.

Usage: inj_compare.py V1_GPU V2_GPU WORKDIR NF AMP out.csv
"""
import csv, glob, os, subprocess, sys
import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ws_tail_check import logsf_lr  # noqa: E402

NT, CHUNK = 1 << 22, 32768


def track_span(z0, w):
    u = np.linspace(0, 1, 2001)
    r = z0 * u + 0.5 * w * u * u
    return r.max() - r.min()


def load_v1_bank(fn):
    lines = open(fn).read().splitlines()
    tf = float([l for l in lines if l.startswith("trials_factor")][0].split()[1])
    W = []
    for l in lines:
        if not l or l[0] in "#t":
            continue
        t = l.split(); nb = int(t[3])
        boxes = [(int(t[4 + 3 * k]), int(t[5 + 3 * k]), float(t[6 + 3 * k])) for k in range(nb)]
        K = np.zeros(max(s + w for s, w, _ in boxes))
        for s, w, a in boxes:
            K[s:s + w] += a
        a, n = np.unique(K[K > 0], return_counts=True)
        W.append((a, n, float(np.sum(K)), float(np.sum(K * K))))
    return tf, W


def run(binary, fft, args):
    for f in glob.glob(fft[:-4] + "_JERK*"):
        os.remove(f)
    subprocess.run([binary, fft, "-cpunorm", "1", "-ncpus", "8", "-sigma", "0.0"] + args, capture_output=True, check=True)
    cf = glob.glob(fft[:-4] + "_JERK*")[0]
    d = np.atleast_1d(np.genfromtxt(cf, names=True)); os.remove(cf)
    return d[d["harmonic"] == 1]


def main():
    v1, v2, work, NF, amp, outcsv = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
    os.makedirs(work, exist_ok=True)
    v1bank = os.path.join(work, "v1bank.txt")
    subprocess.run([v1, "x.fft", "-dumptemplates", v1bank], capture_output=True, check=True)
    tf1, W1 = load_v1_bank(v1bank)
    rows = []
    for setname in ("v1set", "zmid"):
        rng = np.random.default_rng(42 if setname == "v1set" else 4242)
        for fi in range(NF):
            base = os.path.join(work, f"{setname}{fi}")
            inj = []
            for k in range(30):
                r0 = (2 * k + 2) * CHUNK + 10000 + rng.uniform(0, 1)
                z = rng.uniform(-200, 200); w = rng.uniform(-600, 600)
                z0 = z if setname == "v1set" else z - 0.5 * w   # make_fake takes start-of-observation z
                inj.append((r0, z0, w))
            np.savetxt(base + ".injin", inj)
            if not os.path.exists(base + ".fft"):
                subprocess.run([sys.executable, "-I", os.path.join(HERE, "make_fake.py"), base, "--nt", str(NT),
                                "--seed", str(fi + 7 if setname == "v1set" else fi + 107),
                                "--inj", base + ".injin", "--amp-power", str(amp)], check=True)
            truth = np.loadtxt(base + ".truth")
            res = {}
            res["v1_nb4"] = run(v1, base + ".fft", [])
            res["v2_nb4"] = run(v2, base + ".fft", [])
            res["v2_nb8"] = run(v2, base + ".fft", ["-nbox", "8"])
            res["pulscan"] = run(v2, base + ".fft", ["-wmax", "0", "-trials", "pulscan"])
            res["pulscan_cal"] = run(v2, base + ".fft", ["-wmax", "0"])
            for r0, z0, w, rmid in truth:
                win = 0.6 * track_span(z0, w) + 10
                zmid = z0 + 0.5 * w
                for name, d in res.items():
                    sel = np.where(np.abs(d["rbin"] - rmid) <= win)[0]
                    best = (0.0, np.nan, np.nan, np.nan)
                    best_pr = 0.0
                    if sel.size:
                        if name == "v1_nb4":
                            sel = sel[d["sigma"][sel] >= d["sigma"][sel].max() - 4.0]
                            best_pr = float(d["sigma"][sel].max())
                            for i in sel:
                                a, n, s1, s2 = W1[int(d["template"][i])]
                                lp = logsf_lr(d["power"][i] * s2 / s1, a, n, 1.0) + np.log((NT // 2) * tf1)
                                s = 0.0 if lp >= np.log(0.5) else float(-norm.ppf(np.exp(lp)))
                                if s > best[0]:
                                    best = (s, d["z"][i], d["w"][i], d["rbin"][i] - rmid)
                        else:
                            i = sel[np.argmax(d["sigma"][sel])]
                            best = (float(d["sigma"][i]), d["z"][i], d["w"][i], d["rbin"][i] - rmid)
                    rows.append(dict(set=setname, file=fi, config=name, z_start=z0, z_mid=zmid, w=w, rmid=rmid,
                                     sigma=best[0], z_rec=best[1], w_rec=best[2], r_err=best[3]))
                    if name == "v1_nb4":
                        rows.append(dict(set=setname, file=fi, config="v1_nb4_printed", z_start=z0, z_mid=zmid, w=w,
                                         rmid=rmid, sigma=best_pr, z_rec=np.nan, w_rec=np.nan, r_err=np.nan))
            os.remove(base + ".fft")
            print(f"{setname} file {fi} done", flush=True)
    with open(outcsv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    main()
