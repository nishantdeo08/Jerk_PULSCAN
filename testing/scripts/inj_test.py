#!/usr/bin/env python3
"""Injection-recovery test for Jerk PULSCAN.

Makes NF fake .fft files with 30 sinusoids each (one per even chunk) at random
(z, w), runs several search configurations, and records for every injection the best
candidate (harmonic 1) near the true mid-observation frequency:
  sigma as reported (Welch-Satterthwaite) and sigma recomputed with the saddlepoint
  tail (same trials factor), plus the recovered z, w, rbin.

Usage: inj_test.py BIN WORKDIR NF AMP_POWER out.csv
"""
import csv, glob, os, subprocess, sys
import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ws_tail_check import logsf_lr  # noqa: E402

CONFIGS = {
    "jerk_nb4": ["-wmax", "600", "-nbox", "4"],
    "pulscan_w0": ["-wmax", "0"],
    "jerk_nb1": ["-wmax", "600", "-nbox", "1"],
    "jerk_nb2": ["-wmax", "600", "-nbox", "2"],
    "jerk_nb8": ["-wmax", "600", "-nbox", "8"],
}
NT, CHUNK = 1 << 22, 32768


def span(z, w):
    us = -z / w if w != 0 else -1
    rs = [0.0, z + 0.5 * w] + ([z * us + 0.5 * w * us * us] if 0 < us < 1 else [])
    return max(rs) - min(rs)


def covered(z, w, zmax=200, wmax=600):
    return abs(w) <= wmax and (0 <= z <= zmax or 0 <= -z - w <= zmax)


def load_bank(fn):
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


def sigma_lr(y, a, n, ntr):
    lp = logsf_lr(y, a, n, 1.0) + np.log(ntr)
    return 0.0 if lp >= np.log(0.5) else float(-norm.ppf(np.exp(lp)))


def main():
    binary, work, NF, amp, outcsv = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    os.makedirs(work, exist_ok=True)
    banks = {}
    for name, args in CONFIGS.items():
        bf = os.path.join(work, f"bank_{name}.txt")
        subprocess.run([binary, "x.fft"] + args + ["-dumptemplates", bf], capture_output=True, check=True)
        banks[name] = load_bank(bf)
    rows = []
    rng = np.random.default_rng(42)
    for fi in range(NF):
        base = os.path.join(work, f"inj{fi}_a{int(amp)}")
        inj = []
        for k in range(30):
            r0 = (2 * k + 2) * CHUNK + 10000 + rng.uniform(0, 1)
            z = rng.uniform(-200, 200); w = rng.uniform(-600, 600)
            inj.append((r0, z, w))
        np.savetxt(base + ".injin", inj)
        subprocess.run([sys.executable, "-I", os.path.join(HERE, "make_fake.py"), base, "--nt", str(NT),
                        "--seed", str(fi + 7), "--inj", base + ".injin", "--amp-power", str(amp)], check=True)
        truth = np.loadtxt(base + ".truth")
        for name, args in CONFIGS.items():
            for f in glob.glob(base + "_JERK*"): os.remove(f)
            subprocess.run([binary, base + ".fft", "-cpunorm", "1", "-ncpus", "8", "-sigma", "0.0"] + args,
                           capture_output=True, check=True)
            cf = glob.glob(base + "_JERK*")[0]
            d = np.genfromtxt(cf, names=True); os.remove(cf)
            d = d[d["harmonic"] == 1]
            tf, W = banks[name]
            ntr = (NT // 2) * tf
            for r0, z, w, rmid in truth:
                win = 0.6 * span(z, w) + 10
                sel = np.where(np.abs(d["rbin"] - rmid) <= win)[0]
                if sel.size:
                    sel = sel[d["sigma"][sel] >= d["sigma"][sel].max() - 4.0]
                best = dict(sig_ws=0.0, sig_lr=0.0, z=np.nan, w=np.nan, rbin=np.nan)
                for i in sel:
                    a, n, s1, s2 = W[int(d["template"][i])]
                    y = d["power"][i] * s2 / s1
                    slr = sigma_lr(y, a, n, ntr)
                    if slr > best["sig_lr"]:
                        best.update(sig_lr=slr, zl=d["z"][i], wl=d["w"][i], rl=d["rbin"][i])
                    if d["sigma"][i] > best["sig_ws"]:
                        best.update(sig_ws=float(d["sigma"][i]), z=d["z"][i], w=d["w"][i], rbin=d["rbin"][i])
                rows.append(dict(file=fi, amp=amp, config=name, z=z, w=w, rmid=rmid, span=span(z, w),
                                 covered=int(covered(z, w)), sig_ws=best["sig_ws"], sig_lr=best["sig_lr"],
                                 z_rec=best["z"], w_rec=best["w"], r_err=best["rbin"] - rmid))
        for ext in (".fft",):
            os.remove(base + ext)
        print(f"file {fi} done", flush=True)
    with open(outcsv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    main()
