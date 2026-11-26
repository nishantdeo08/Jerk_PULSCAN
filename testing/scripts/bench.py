#!/usr/bin/env python3
"""Benchmark Jerk PULSCAN (CPU / GPU) and reference PULSCAN on one .fft file.

Each configuration is run REPS times; the median of the parsed timings is reported.
Usage: bench.py file.fft jerk_dir pulscan_ref_binary out.csv [reps]
"""
import csv, os, re, statistics, subprocess, sys, glob

fft, jdir, pref, outcsv = sys.argv[1:5]
REPS = int(sys.argv[5]) if len(sys.argv) > 5 else 3
CPU, GPU = os.path.join(jdir, "jerk_pulscan"), os.path.join(jdir, "jerk_pulscan_gpu")
num = r"([0-9.]+)"


def run(cmd):
    out = re.sub(r"\x1b\[[0-9;]*m", "", subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    for f in glob.glob(fft[:-4] + "_*pulscand"):
        os.remove(f)
    return out


def parse_cpu(o):
    tb = float(re.search(r"Building templates took\s+" + num, o).group(1))
    srch = sum(float(x) for x in re.findall(r"Searching \(harmonic \d+\) took " + num, o))
    tot = float(re.search(r"Total time spent was\s+\S*?" + num, o).group(1))
    return dict(build_s=tb, search_s=srch, total_s=tot)


def parse_gpu(o):
    tb = float(re.search(r"Building templates took:\s+" + num, o).group(1)) / 1e3
    srch = float(re.search(r"Total recursive boxcar search time:\s+" + num, o).group(1)) / 1e3
    tot = float(re.search(r"Total time spent was\s+\S*?" + num, o).group(1)) / 1e3
    return dict(build_s=tb, search_s=srch, total_s=tot)


def parse_ref(o):
    srch = float(re.search(r"Searching the data took\s+" + num, o).group(1))
    return dict(build_s=0.0, search_s=srch, total_s=float("nan"))


def bank_info(args):
    o = run([CPU, "x.fft"] + args + ["-dumptemplates", "/dev/null"])
    m = re.search(r"(\d+) templates, (\d+) boxcars", o)
    return int(m.group(1)), int(m.group(2))


CONFIGS = []
base = ["-zmax", "200", "-wmax", "600", "-nbox", "4"]
# CPU thread scaling (default search)
for n in (1, 2, 4, 8):
    CONFIGS.append(("cpu", f"default ncpus={n}", base + ["-ncpus", str(n)]))
# GPU parameter sweeps
CONFIGS.append(("gpu", "default", base + ["-ncpus", "8"]))
CONFIGS.append(("gpu", "default cpunorm", base + ["-ncpus", "8", "-cpunorm", "1"]))
for nb in (1, 2, 8):
    CONFIGS.append(("gpu", f"nbox={nb}", ["-zmax", "200", "-wmax", "600", "-nbox", str(nb), "-ncpus", "8"]))
for wm in (0, 200, 1000):
    CONFIGS.append(("gpu", f"wmax={wm}", ["-zmax", "200", "-wmax", str(wm), "-nbox", "4", "-ncpus", "8"]))
for h in (2, 4, 8):
    CONFIGS.append(("gpu", f"numharm={h}", base + ["-numharm", str(h), "-ncpus", "8"]))
# PULSCAN-equivalent comparisons
CONFIGS.append(("cpu", "wmax=0 ncpus=8 (PULSCAN-equivalent)", ["-zmax", "200", "-wmax", "0", "-ncpus", "8"]))
CONFIGS.append(("ref", "pulscan.c zmax=200 ncpus=8", ["-zmax", "200", "-ncpus", "8"]))

KINDS = os.environ.get("KINDS", "cpu,gpu,ref").split(",")
rows = []
for kind, label, args in CONFIGS:
    if kind not in KINDS:
        continue
    binary = {"cpu": CPU, "gpu": GPU, "ref": pref}[kind]
    parse = {"cpu": parse_cpu, "gpu": parse_gpu, "ref": parse_ref}[kind]
    reps = 1 if label.endswith("ncpus=1") else REPS
    res = [parse(run([binary, fft] + args)) for _ in range(reps)]
    med = {k: statistics.median(r[k] for r in res) for k in res[0]}
    nt, nbx = bank_info([a for a in args if a not in ()]) if kind != "ref" else (100, 100)
    row = dict(kind=kind, config=label, templates=nt, boxcars=nbx, **{k: round(v, 4) for k, v in med.items()})
    rows.append(row)
    print(row, flush=True)

with open(outcsv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
