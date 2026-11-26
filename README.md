# Jerk PULSCAN

A jerk-search extension of [PULSCAN](https://github.com/jack-white1/pulscan). PULSCAN convolves the
normalised FFT power spectrum with a single boxcar of width z+1 (constant fdot). Jerk PULSCAN
convolves it with a **recursive boxcar**: a kernel made by adding n boxcars of different widths.
The kernel approximates how a signal with both fdot (z) and fddot (w) spreads its power across
Fourier bins.

Three implementations share the same templates, statistics and output format:

| File | Language | Notes |
|---|---|---|
| `jerk_pulscan.py` | Python (numpy, scipy) | Reference implementation; output is byte-identical to the CPU version |
| `jerk_pulscan.c` | C + OpenMP | CPU version, same structure as `pulscan.c` |
| `jerk_pulscan_gpu.cu` | CUDA | GPU version |
| `jerk_common.h` | C | Shared host code: templates, statistics, I/O |

No external dependencies beyond OpenMP / CUDA. Unlike PULSCAN, the C and CUDA versions don't need
`localcdflib` (see the Statistics section).

## Build and run

```bash
make cpu                      # ./jerk_pulscan
make gpu ARCH=sm_90           # ./jerk_pulscan_gpu  (ARCH defaults to "native")

./jerk_pulscan     data.fft -ncpus 16 -zmax 200 -wmax 600 -nbox 4 -numharm 4
./jerk_pulscan_gpu data.fft            -zmax 200 -wmax 600 -nbox 4 -numharm 4
python3 jerk_pulscan.py data.fft       -zmax 200 -wmax 600 -nbox 4 -numharm 4
```

| Option | Default | Meaning |
|---|---|---|
| `-zmax`, `-zstep` | 200, 2 | z grid: z = 0, zstep, …, zmax (z = fdot·T²) |
| `-wmax`, `-wstep` | 600, 20 | w grid: w = −wmax … +wmax (w = fddot·T³). `-wmax 0` gives an acceleration-only search |
| `-nbox` | 4 | Number of boxcars (levels) per recursive-boxcar template |
| `-numharm` | 1 | Harmonic stages 1…numharm (PULSCAN-style harmonic summing, up to 16) |
| `-sigma` | 2.0 | Output threshold |
| `-chunkwidth` | 32768 | One candidate per template per chunk (GPU: must be a multiple of 1024) |
| `-normalizechunkwidth` | zmax·30 | Median/MAD normalisation chunk (CPU, Python, GPU `-cpunorm 1`) |
| `-templates FILE` | – | Use a template bank from a file (e.g. your own boxcar sets) |
| `-dumptemplates FILE` | – | Write the template bank and exit |
| `-ncpus` | 1 | OpenMP threads (CPU; GPU host side) |
| `-cpunorm` (GPU only) | 0 | 1 = exact CPU normalisation on the host instead of GPU median-of-medians |

Output: `<file>_JERK_ZMAX_<z>_WMAX_<w>_NUMHARM_<h>_NBOX_<n>_<cpu|py|gpu|gpu_cpunorm>.jpulscand`. It's
a text table sorted by sigma with columns `sigma power period_ms frequency_hz rbin f-dot z f-ddot w
acceleration jerk harmonic template`. `rbin` is the Fourier frequency at mid-observation. `power` is
the chi²-equivalent power (equal to PULSCAN's power column when w = 0).

## Algorithm

### 1. Kernel shape for a (z, w) signal
The Fourier frequency drifts over the observation as r(u) = z·u + (w/2)·u², with u = t/T in [0, 1].
Power lands in each bin in proportion to the time the signal spends there, ∝ 1/|dr/du|.

* For **w = 0** this profile is flat: PULSCAN's boxcar.
* For **w ≠ 0** it is monotone, rising towards one edge (and piling up at the turning point if
  dr/du = 0 inside the observation).

The starting frequency sits at an unknown fraction of a bin, so the per-bin dwell time is taken as
the maximum over that sub-bin offset. This is why a drift of z bins covers z+1 bins, the same
reasoning as PULSCAN's z+1.

### 2. Recursive boxcar ("layer cake")
The dwell profile is quantised into `nbox` equal-height levels. Level k is a boxcar covering every
bin whose dwell is above (k−1)/nbox of the peak. The kernel is the **sum of these nbox boxcars**,
and boxcars of identical extent are merged (weights added).

* w = 0 collapses to **one boxcar of width z+1**, exactly PULSCAN.
* Large |w| gives nested boxcars of decreasing width stacked towards the dense edge (example below).

```
z=100, w=-200  (turns around at mid-observation):
   bins 0..25  weight 1   (whole drift)
   bins 21..25 weight 1
   bins 24..25 weight 2   (turning point)
```

### 3. Convolution
For K = Σₖ aₖ·Box(sₖ, wₖ):

    y[i] = Σₖ aₖ · ( C[i + sₖ + wₖ] − C[i + sₖ] ),     C[j+1] = C[j] + X[j]

C is the recursive running sum, the same recursion PULSCAN uses to grow its boxcar one bin at a
time. Each boxcar costs two reads whatever its width, so a template costs O(nbox) per bin rather
than O(kernel length).

* **CPU:** float64 running sums per chunk (plus a halo of the longest kernel).
* **GPU:** each block loads a 1024-bin tile plus halo into shared memory, removes the expected
  mean (2D) and builds the running sum with a block scan in float32. It then evaluates 32 templates
  and reduces the per-chunk maximum with a 64-bit `atomicMax` on a packed (power, index) key. That
  gives the same per-chunk candidates as the CPU version, including tie-breaking.

### 4. Harmonics
Same as PULSCAN: X_j = Σ_{h=1..H} Σ_{k<h} P[h·j + k]. Harmonic h drifts h·z, h·w bins, and this
decimation maps it back to z, w, so one template bank serves every harmonic stage.

### 5. Statistics
y is a weighted sum of χ²₂ variables (each X bin is D = H(H+1)/2 powers). It is treated as
c·χ²_ν (Welch–Satterthwaite), with c = S2/S1 and ν = 2·D·S1²/S2, where S1 = ΣK and S2 = ΣK². For
a single unit boxcar this is exactly PULSCAN's statistic (c = 1, ν = 2D(z+1)).

The χ² tail is computed with a log-space incomplete gamma function. PULSCAN's asymptotic series only
terminates for integer half-dof and gives NaN for the non-integer ν here. The inverse normal is a
thread-safe replacement for `cdfnor`.

The number of independent trials is N_bins × max(1, zmax/6.95) × (number of w values). This is
PULSCAN's Anderson & Ransom (2018) factor multiplied by the number of w trials, and is a
**v1 approximation to revisit during testing**.

## Consistency checks done on `sample_data/1298us_binary.fft`

* `-wmax 0` (with `-nbox 1` or `-nbox 4`) reproduces `pulscan.c` (`-zmax 200 -zstep 2`): the same
  89 candidates with the same z, and sigma and power equal to print precision (Δσ < 1e-4, relative
  Δpower < 1e-6). rbin is shifted because PULSCAN reports the window
  start + z/2 relative to bin 1; Jerk PULSCAN reports the mid-observation frequency.
* Python and C give **byte-identical** template banks and candidate files
  (`-zmax 40 -wmax 100 -numharm 3`).
* GPU: compiled for sm_80 (device code: 32 registers, no spills). It has **not been run on a GPU
  yet**. A numpy emulation of its float32 arithmetic and reduction logic reproduces the CPU
  candidate list exactly (sigma differs by ≤ 1e-4).
* Default search (`zmax 200, wmax 600, nbox 4`, 6161 templates): about 22 s on 2 CPU threads.

## Known limitations / next steps (testing and benchmarking phase)

* The kernel model uses dwell time per bin (stationary phase). It ignores the sinc/Fresnel response
  near the edges and the Airy-type response at the turning point.
* Each level is the convex hull of its level set, so exactly nbox boxcars per template (fewer after
  merging).
* The effective-trials formula for (z, w) needs calibration (e.g. on noise-only data).
* No candidate sifting or deduplication across templates (same as PULSCAN).
* The GPU default normalisation is PULSCAN's median-of-medians (data truncated to a multiple of
  4096 bins). Use `-cpunorm 1` for results directly comparable with the CPU and Python versions.
