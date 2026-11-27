#!/usr/bin/env python3
"""Timing study: Jerk PULSCAN (v2 search; v3 = v2 + coherent refinement) vs standard PULSCAN.

All runs use the best core configuration found beforehand: 8 OpenMP threads (4 cores x 2 HT),
OMP_PROC_BIND=close, OMP_PLACES=threads. Median of REPS runs. The trials cache is warm
(calibration is a one-off cost reported separately).

Usage: timing_study.py JERK_DIR PULSCAN_CPU PULSCAN_GPU WORKDIR out.csv [reps]
"""
import csv, glob, os, re, statistics, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENV = dict(os.environ, OMP_PROC_BIND="close", OMP_PLACES="threads")
num = r"([0-9.]+)"


def run(cmd, cwd):
    out = subprocess.run(cmd, capture_output=True, text=True, check=True, env=ENV, cwd=cwd).stdout
    out = re.sub(r"\x1b\[[0-9;]*m", "", out)
    for f in set(glob.glob(os.path.join(cwd, "*_JERK*")) + glob.glob(os.path.join(cwd, "*_ZMAX*")) + glob.glob(os.path.join(cwd, "*.gpucand"))):
        os.remove(f)
    return out


def grab(pattern, out, scale=1.0, total=True):
    v = [float(x) for x in re.findall(pattern, out)]
    return (sum(v) if total else v[-1]) * scale if v else float("nan")


def main():
    jdir, pcpu, pgpu, work, outcsv = sys.argv[1:6]
    reps = int(sys.argv[6]) if len(sys.argv) > 6 else 3
    os.makedirs(work, exist_ok=True)
    files = {}
    for lg in (22, 23, 24):
        base = os.path.join(work, f"noise_{lg}")
        if not os.path.exists(base + ".fft"):
            subprocess.run([sys.executable, "-I", os.path.join(HERE, "make_fake.py"), base, "--nt", str(1 << lg), "--seed", str(lg)], check=True)
        files[f"synthetic T={((1 << lg) * 6.4e-5):.0f} s"] = (base + ".fft", (1 << lg) * 6.4e-5)
    sample = os.path.join(work, "sample.fft")
    if not os.path.exists(sample):
        os.symlink("/home/nishant/SPOTLIGHT/pulscan/sample_data/1298us_binary.fft", sample)
        os.symlink("/home/nishant/SPOTLIGHT/pulscan/sample_data/1298us_binary.inf", os.path.join(work, "sample.inf"))
    files["real sample T=602 s"] = (sample, 602.112)
    J, JG = os.path.join(jdir, "jerk_pulscan"), os.path.join(jdir, "jerk_pulscan_gpu")
    rows = []
    for fname, (path, T) in files.items():
        for H in (1, 4, 8):
            cases = [
                ("PULSCAN CPU", [pcpu, path, "-zmax", "200", "-ncpus", "8", "-numharm", str(H)],
                 lambda o: (grab(r"Searching the data took\s+" + num, o), grab(r"took\s+" + num, o))),
                ("Jerk CPU", [J, path, "-ncpus", "8", "-numharm", str(H), "-refine", "0"],
                 lambda o: (grab(r"Searching \(harmonic \d+\) took " + num, o), grab(r"Total time spent was\s+" + num, o))),
                ("Jerk GPU", [JG, path, "-ncpus", "8", "-numharm", str(H), "-refine", "0"],
                 lambda o: (grab(r"Total recursive boxcar search time:\s+" + num, o, 1e-3), grab(r"Total time spent was\s+" + num, o, 1e-3))),
            ]
            if H == 4:   # PULSCAN GPU is fixed: harmonics 1-4, 10 power-of-2 boxcars up to 256 (no options)
                cases.insert(1, ("PULSCAN GPU (fixed 4 harm, 10 boxcars)", [pgpu, path],
                                 lambda o: (grab(r"Boxcar filtering took:\s+" + num, o, 1e-3),
                                            grab(r"Overall GPU time taken:\s+" + num, o, 1e-3))))
            if H in (1, 4):
                cases.append(("Jerk GPU + refine 50", [JG, path, "-ncpus", "8", "-numharm", str(H), "-refine", "50"],
                              lambda o: (grab(r"Coherent refinement of \d+ candidate\(s\) took:\s+" + num, o, 1e-3),
                                         grab(r"Total time spent was\s+" + num, o, 1e-3))))
            for name, cmd, parse in cases:
                res = [parse(run(cmd, work)) for _ in range(reps)]
                s = statistics.median(r[0] for r in res)
                tt = statistics.median(r[1] for r in res)
                row = dict(data=fname, T_s=T, numharm=H, program=name, search_s=round(s, 4), total_s=round(tt, 4),
                           realtime_factor=round(T / tt, 1) if tt == tt and tt > 0 else "")
                rows.append(row)
                print(row, flush=True)
    with open(outcsv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
