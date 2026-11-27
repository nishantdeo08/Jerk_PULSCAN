# Jerk PULSCAN v3

A jerk-search extension of [PULSCAN](https://github.com/jack-white1/pulscan). PULSCAN convolves the
normalised FFT power spectrum with a single boxcar of width z+1 (constant fdot). Jerk PULSCAN
convolves it with a **recursive boxcar**: a kernel made by adding n boxcars of different widths,
which approximates how a signal with both fdot (z) and fddot (w) spreads its power across Fourier
bins.

Three implementations share the same templates, statistics and output format:

| File | Language | Notes |
|---|---|---|
| `jerk_pulscan.py` | Python (numpy, scipy) | Reference implementation; byte-identical template banks, candidates agree with C to \|Δσ\| ≤ 1e-4 |
| `jerk_pulscan.c` | C + OpenMP | CPU version |
| `jerk_pulscan_gpu.cu` | CUDA | GPU version |
| `jerk_common.h` | C | Shared host code: templates, statistics, trials calibration, I/O |
| `jerk_refine.h` | C | v3: coherent (r, z, w) refinement, acceleration and jerk with errors |

No external dependencies beyond OpenMP / CUDA.

## Build and run

```bash
make cpu                      # ./jerk_pulscan
make gpu ARCH=sm_80           # ./jerk_pulscan_gpu  (ARCH defaults to "native", needs CUDA >= 11.6)

./jerk_pulscan     data.fft -ncpus 16 -zmax 200 -wmax 600 -nbox 4 -numharm 4
./jerk_pulscan_gpu data.fft            -zmax 200 -wmax 600 -nbox 4 -numharm 4
python3 jerk_pulscan.py data.fft       -zmax 200 -wmax 600 -nbox 4 -numharm 4
```

The first run with a new (zmax, zstep, wmax, wstep, nbox, numharm, normalisation) combination
calibrates the number of independent trials on simulated noise (GPU ~2–5 s per harmonic stage,
~35 s for 8 stages; CPU several times longer) and caches it in `~/.cache/jerk_pulscan/trials_v3.txt`
(override with `JERK_PULSCAN_CACHE`). Later runs read the cache.

**Recommended threading:** use all hardware threads and pin them, e.g.
`OMP_PROC_BIND=close OMP_PLACES=threads ./jerk_pulscan data.fft -ncpus 8` (fastest and most stable
on a 4-core/8-thread laptop CPU).

| Option | Default | Meaning |
|---|---|---|
| `-zmax`, `-zstep` | 200, 2 | z grid: z = 0, zstep, …, zmax. **z = fdot·T² at mid-observation** |
| `-wmax`, `-wstep` | 600, 20 | w grid: w = k·wstep, \|w\| ≤ wmax, always including w = 0. `-wmax 0` is exactly a PULSCAN search |
| `-nbox` | 4 | Number of levels (boxcars) per jerk template |
| `-numharm` | 1 | Harmonic stages 1…numharm (PULSCAN-style harmonic summing, up to 16) |
| `-sigma` | 2.0 | Output threshold |
| `-chunkwidth` | 32768 | One candidate per template per chunk (GPU: multiple of 4096) |
| `-normalizechunkwidth` | zmax·30 | Median/MAD normalisation chunk (CPU, Python, GPU `-cpunorm 1`) |
| `-trials` | `calib` | `calib`: calibrated trials (cached). `pulscan`: v1/PULSCAN analytic N·zmax/6.95·n_w |
| `-recalibrate` | – | Ignore the cache and calibrate again |
| `-templates FILE` | – | Use a template bank from a file (calibrated trials stored in the file are used) |
| `-dumptemplates FILE` | – | Write the template bank (with calibrated trials) and exit |
| `-ncpus` | 1 | OpenMP threads |
| `-cpunorm` (GPU only) | 0 | 1 = exact CPU median/MAD normalisation on the host instead of GPU median-of-medians |
| `-refine` | 50 | Coherently refine the N best candidate clusters (0 = off); writes `.jrefined` |
| `-refinesnap` | – | Also fit the 4th phase derivative (snap) in the refinement (tight orbits, T/Pb ≳ 0.05) |

Unknown options and invalid values (zstep, wstep, nbox < 1, negative zmax/wmax) are errors.

Output: `<file>_JERK_ZMAX_<z>_WMAX_<w>_NUMHARM_<h>_NBOX_<n>_<cpu|py|gpu|gpu_cpunorm>.jpulscand`, a
text table sorted by sigma with columns `sigma power period_ms frequency_hz rbin f-dot z f-ddot w
acceleration jerk harmonic template`. `rbin`, `z`, `f-dot` and `acceleration` refer to the middle of
the observation. `power` is the χ²-equivalent power (equal to PULSCAN's power for w = 0 templates).

## Algorithm

### 1. Template bank
A signal with mid-observation Fourier frequency r_mid drifts as

    r(x) = r_mid + z·x + (w/2)·x²,   x = t/T − 1/2 ∈ [−1/2, 1/2]

A power spectrum cannot tell which way time runs: x → −x maps (z, w) to (−z, w) with the same
power profile. Searching z ≥ 0 and all w therefore covers |z| ≤ zmax, |w| ≤ wmax completely and
without duplicates. (v1 used the start-of-observation z, which duplicated ~23% of the bank and
missed every signal whose frequency has a minimum inside the observation.)

* **w = 0** templates are PULSCAN's boxcar of width z+1, so `-wmax 0` reproduces PULSCAN.
* **w ≠ 0** templates: the expected power profile is computed numerically (FFT of a noiseless
  chirp, zero-padded 8×, integrated over the unknown sub-bin offset), then quantised into `nbox`
  equal-height levels (a "layer cake" of nested boxcars). The level scaling is chosen per
  template to maximise the matched-filter efficiency η = ΣKS/√(ΣK²ΣS²) against the true profile.
  (v1 used the stationary-phase dwell time, which diverges at a turning point and put most of
  the weight on one or two bins.)
* Identical kernels are removed (default bank: 6161 → 4778 templates).

### 2. Convolution
For K = Σₖ aₖ·Box(sₖ, wₖ):

    y[i] = Σₖ aₖ · ( C[i + sₖ + wₖ] − C[i + sₖ] ),     C[j+1] = C[j] + X[j]

Each boxcar costs two reads whatever its width.

* **CPU:** 2048-bin sub-blocks (cache blocking), float32 running sums with the mean removed.
* **GPU:** each block loads a 4096-bin tile plus halo into shared memory, removes the mean, builds
  the running sum with a block scan, evaluates 64 templates and reduces the per-chunk maximum
  with a 64-bit `atomicMax` on a packed (power, index) key.

### 3. Harmonics
Same as PULSCAN: X_j = Σ_{h=1..H} Σ_{k<h} P[h·j + k]. One template bank serves every stage.

### 4. Significance
* **Tail probability.** y is a weighted sum of χ² variables. Single-weight kernels (all PULSCAN
  templates) use the exact χ² tail. Weighted kernels use the Barndorff-Nielsen r* saddlepoint
  approximation, validated against Monte Carlo. (v1's Welch–Satterthwaite approximation overstated
  significance by 1.4σ on average and up to 3.7σ.)
* **Trials.** The number of independent trials per bin is calibrated on 8.4 M bins of simulated
  complex Gaussian noise, normalised the same way as the data, using the minimum p per chunk (and
  per group of 2–16 chunks) and a ×1.5 safety factor. On 30 independent noise files the
  trials-corrected global maximum exceeds 2σ in 3–7% of files (ideal 2.3%).
* **Two looks (never worse than PULSCAN).** PULSCAN (w = 0) templates are scored with the trials of
  the PULSCAN-only search, jerk templates with the trials of the full bank, and both pay ×2 for
  the two looks. A signal that PULSCAN detects is therefore detected by Jerk PULSCAN with at most
  ln 2/σ ≈ 0.1σ less significance, while jerk signals gain from the jerk templates.

### 5. Coherent refinement, acceleration and jerk (v3)
The incoherent search detects signals, but a sum of powers cannot pin down (z, w): many (z, w)
give nearly the same power profile, so the template (z, w) is right only ~14% of the time. v3
refines every candidate cluster (`-refine N`, default 50) with the complex spectrum, fitting the
exact Fourier response of a chirp,

    A_k(r, z, w) = ∫₀¹ exp(2πi[r u + z (u−½)²/2 + w (u−½)³/6] − 2πi k u) du

and maximising the coherent power Σ_h |Σ_k X_k A*_k(h r, h z, h w)|² / Σ_k|A_k|² over harmonics
h = 1…H (as PRESTO does for accelsearch candidates):

1. coarse grid over the whole search space (Δz = 2, Δw = 20, half-bin r via one FFT per (z, w));
2. Nelder–Mead on continuous (r, z, w) (plus snap with `-refinesnap`);
3. covariance = 2·H⁻¹ from the numerical Hessian (ΔP = 1 contour);
4. physical values at mid-observation with full error propagation:
   f = r/T, ḟ = z/T², f̈ = w/T³, **acceleration a = c·ḟ/f** (PULSCAN/PRESTO convention) and
   **jerk j = da/dt = c·(f̈/f − ḟ²/f²)** (exact derivative; v1/v2 printed c·f̈/f from the grid w).

Output `<…>.jrefined`: incoherent sigma, coherent power and sigma, frequency, period, rbin, z, w,
ḟ, f̈, acceleration and jerk, each with its 1σ error.

Validation (testing/scripts/val_v3.py): chirps — every refined signal at the right (z, w), median
|Δz| 0.08–0.32, |Δw| 1.4–3.3, |Δr| 0.04–0.09 bins, pull widths ≈ 1; binary pulsars with a real
Roemer delay and 4 harmonics — acceleration to 0.4%, jerk to ~4% of its value with calibrated
errors; for tight orbits the 4th-order phase term biases the acceleration slightly (use
`-refinesnap`).

### 6. GPU normalisation
PULSCAN's median-of-medians over-estimates the MAD of Gaussian noise by 4.3%, which biased the
normalised powers ~8% low. The MAD scale is corrected from 1.4826 to 1.4210.

## Testing

`testing/` contains the test harness used to validate v1 and v2: synthetic data generator,
noise calibration, injection recovery, template fidelity, statistics checks and benchmarks. See
the comparison report for results.

## Known limitations

* The `.jpulscand` (z, w, rbin) are the incoherent template values (approximate); use the
  `.jrefined` values. Refinement assumes a cubic phase (quartic with `-refinesnap`): very tight
  orbits (T/Pb ≳ 0.2) need an orbital fit.
* No candidate sifting across templates (same as PULSCAN).
* The trials calibration is measured at moderate tail depth and extrapolated with a ×1.5 safety
  factor; very high thresholds rely on that extrapolation.
