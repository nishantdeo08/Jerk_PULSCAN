#!/usr/bin/env python3
"""Null (noise-only) calibration of Jerk PULSCAN significance.

For R noise realisations, run the search with a template bank whose trials_factor is
set so that num_trials = 1 (reported sigma = single-trial sigma). For every chunk the
minimum single-trial p over all templates is p_min ~ Beta(1, N_eff_chunk) under H0,
so N_eff_chunk = -n / sum(log(1-p_min)) (MLE). This is compared with the code's
assumption: chunkwidth * trials_factor.
Also reports the false-alarm behaviour of the *trials-corrected* sigma.

Usage: noise_calib.py BIN R config_name [search args...]
"""
import os, subprocess, sys, glob
import numpy as np
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ws_tail_check import logsf_lr, load_bank as load_w
USE_LR = os.environ.get("LR", "0") == "1"

HERE = os.path.dirname(os.path.abspath(__file__))


def run(binary, fft, args):
    out = subprocess.run([binary, fft] + args, capture_output=True, text=True)
    if out.returncode != 0:
        print(out.stdout[-2000:], out.stderr[-2000:]); sys.exit(1)
    return out.stdout


def main():
    binary, R, name = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    sargs = sys.argv[4:]
    work = os.environ.get("WORK", ".")
    nt, chunk = 1 << 22, 32768
    Nh = nt // 2
    bank = os.path.join(work, f"bank_{name}.txt")
    # 1) dump the bank and record the code's own trials factor
    run(binary, "x.fft", sargs + ["-dumptemplates", bank])
    lines = open(bank).read().splitlines()
    tf_code = float([l for l in lines if l.startswith("trials_factor")][0].split()[1])
    with open(bank, "w") as f:
        for l in lines:
            f.write(("trials_factor %.17g" % (1.0 / Nh)) if l.startswith("trials_factor") else l)
            f.write("\n")
    rmid = np.array([float(l.split()[2]) for l in lines if l and l[0] not in "#t"])
    WB = load_w(bank) if USE_LR else None
    pmins, gmax_corr = [], []
    for r in range(R):
        base = os.path.join(work, f"noise_{r}")
        if not os.path.exists(base + ".fft"):
            subprocess.run([sys.executable, "-I", os.path.join(HERE, "make_fake.py"), base,
                            "--nt", str(nt), "--seed", str(1000 + r)], check=True)
        for f in glob.glob(base + "_JERK*"): os.remove(f)
        run(binary, base + ".fft", sargs + ["-templates", bank, "-sigma", "0.0"])
        cf = glob.glob(base + "_JERK*")[0]
        d = np.genfromtxt(cf, names=True)
        os.remove(cf)
        idx = np.rint(d["rbin"] - rmid[d["template"].astype(int)]).astype(int)  # window start bin
        chunk_id = idx // chunk
        logp = norm.logsf(d["sigma"])
        if USE_LR:  # recompute single-trial logp with the saddlepoint tail for the candidates that can matter
            tid = d["template"].astype(int)
            for c in np.unique(chunk_id):
                m = np.where(chunk_id == c)[0]
                m = m[d["sigma"][m] >= d["sigma"][m].max() - 4.0]
                for i in m:
                    _, _, a, n = WB[tid[i]]
                    S1 = np.sum(a * n); S2 = np.sum(a * a * n)
                    logp[i] = logsf_lr(d["power"][i] * S2 / S1, a, n, 1.0)
                rest = np.setdiff1d(np.where(chunk_id == c)[0], m)
                logp[rest] = 0.0
        for c in np.unique(chunk_id):
            pmins.append(np.exp(logp[chunk_id == c].min()))
        # trials-corrected global max sigma as the code would report it
        lp_glob = logp.min() + np.log(Nh * tf_code)
        gmax_corr.append(0.0 if lp_glob >= np.log(0.5) else -norm.ppf(np.exp(lp_glob)))
    pmins = np.array(pmins)
    n_eff_chunk = -len(pmins) / np.sum(np.log1p(-pmins))
    n_code_chunk = chunk * tf_code
    g = np.array(gmax_corr)
    print(f"[{name}{' (saddlepoint p)' if USE_LR else ''}] R={R} realisations, {len(pmins)} chunk minima")
    print(f"  code trials per bin  : {tf_code:.1f}")
    print(f"  measured trials/bin  : {n_eff_chunk / chunk:.1f}   (ratio code/measured = {n_code_chunk / n_eff_chunk:.2f})")
    print(f"  global max corrected sigma over realisations: mean {g.mean():.2f}, max {g.max():.2f}, "
          f"frac > 0: {np.mean(g > 0):.2f}  (calibrated: frac>0 = 0.5, P(>2) = 0.023)")
    np.savez(os.path.join(work, f"calib_{name}.npz"), pmins=pmins, gmax=g, tf_code=tf_code)


if __name__ == "__main__":
    main()
