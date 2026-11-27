// Jerk PULSCAN v3 - coherent (r, z, w) refinement of candidates
//
// The incoherent recursive-boxcar search detects signals but, being a sum of powers, cannot
// tell (z, w) apart well: many (z, w) produce similar power profiles. The complex spectrum
// keeps the phase, which removes that degeneracy. For each detected candidate this module
// fits the exact Fourier response of a chirp
//
//     A_k(r, z, w) = int_0^1 exp(2 pi i [ r u + z (u-1/2)^2/2 + w (u-1/2)^3/6 ] - 2 pi i k u) du
//
// (r, z, w at MID-observation) to the normalised complex spectrum X_k, maximising the
// coherent matched-filter power, summed over harmonics h = 1..H (harmonic h has h r, h z, h w):
//
//     P(r, z, w) = sum_h | sum_k X_k conj(A_k(h r, h z, h w)) |^2 / sum_k |A_k|^2
//
// Under noise each harmonic term is chi^2 with 2 dof scaled to mean 2 (same units as PULSCAN).
//
// Evaluation trick: sum_k X_k conj(A_k) = (1/M) sum_m y_m exp(-2 pi i phi(u_m)), where y_m is the
// band of the spectrum around the candidate transformed back to M time samples (one FFT per
// candidate and harmonic). For a fixed (z, w) all r on a half-bin grid then follow from one FFT.
//
// Steps per candidate: (1) coarse grid over the whole (z, w) search space (dz = 2, dw = 20,
// half-bin r) -> best seed; (2) Nelder-Mead on continuous (r, z, w); (3) numerical Hessian of P;
// covariance = 2 H^-1 (the Delta P = 1 contour is the 1-sigma region for P/2 = log-likelihood);
// (4) physical parameters with full error propagation:
//     evaluated at the START of the observation (the user-facing reference for z, as in v1):
//     f = r0/T, fdot = z0/T^2, fddot = w0/T^3
//     a = c fdot / f                       (PULSCAN/PRESTO convention)
//     j = da/dt = c (fddot/f - fdot^2/f^2)  (exact time derivative of a = c fdot / f)

#ifndef JERK_REFINE_H
#define JERK_REFINE_H

#include "jerk_common.h"

typedef struct {
    double r, z, w, s;       // refined fundamental bin, z, w (and snap s = fdddot T^4 if fitted) at mid-observation
    double cov[4][4];        // covariance of (r, z, w[, s])
    double er, ez, ew, es;   // 1-sigma errors (sqrt of diagonal); NaN if the Hessian is not negative definite
    int    npar;             // 3 = (r, z, w); 4 = (r, z, w, s)
    double power;            // coherent power summed over harmonics (noise mean 2H)
    double sigma_coh;        // single-trial sigma of that power (chi^2 with 2H dof)
    int    nharm;
    // seed (incoherent candidate)
    double sigma_incoh, r_incoh, z_incoh, w_incoh;
    int    template_id;
} jp_refined_t;

/* ---------------- normalised complex spectrum ---------------- */

// Same per-chunk median/MAD normalisation as jp_normalised_powers, but keeps re and im.
static inline float* jp_normalised_complex(const float* data, long N, long chunk_size) {
    float* Xc = (float*)malloc(sizeof(float) * 2 * N);
    long nchunks = (N + chunk_size - 1) / chunk_size;
    #pragma omp parallel for schedule(dynamic)
    for (long c = 0; c < nchunks; c++) {
        long s = c * chunk_size, e = (s + chunk_size < N) ? s + chunk_size : N, n = e - s;
        float* re = (float*)malloc(sizeof(float) * n);
        float* im = (float*)malloc(sizeof(float) * n);
        float* scratch = (float*)malloc(sizeof(float) * n);
        for (long i = 0; i < n; i++) { re[i] = data[2 * (s + i)]; im[i] = data[2 * (s + i) + 1]; }
        jp_normalize_chunk(re, n, scratch);
        jp_normalize_chunk(im, n, scratch);
        for (long i = 0; i < n; i++) { Xc[2 * (s + i)] = re[i]; Xc[2 * (s + i) + 1] = im[i]; }
        free(re); free(im); free(scratch);
    }
    Xc[0] = Xc[1] = 0.0f;
    return Xc;
}

// Host emulation of the GPU median-of-medians normalisation, keeping re and im
static inline float* jp_mom_normalised_complex(const float* data, long N) {
    float* Xc = (float*)calloc(2 * N, sizeof(float));
    #pragma omp parallel for
    for (long b = 0; b < N / 4096; b++) {
        float re[4096], im[4096];
        for (int i = 0; i < 4096; i++) { re[i] = data[2 * (b * 4096 + i)]; im[i] = data[2 * (b * 4096 + i) + 1]; }
        jp_mom_block(re); jp_mom_block(im);
        for (int i = 0; i < 4096; i++) { Xc[2 * (b * 4096 + i)] = re[i]; Xc[2 * (b * 4096 + i) + 1] = im[i]; }
    }
    Xc[0] = Xc[1] = 0.0f;
    return Xc;
}

/* ---------------- FFT with a precomputed twiddle table ---------------- */

typedef struct { int n; double* c; double* s; } jp_fftplan_t;

static inline void jp_fftplan_init(jp_fftplan_t* p, int n) {
    p->n = n; p->c = (double*)malloc(sizeof(double) * (n / 2)); p->s = (double*)malloc(sizeof(double) * (n / 2));
    for (int k = 0; k < n / 2; k++) { p->c[k] = cos(-2.0 * M_PI * k / n); p->s[k] = sin(-2.0 * M_PI * k / n); }
}
static inline void jp_fftplan_free(jp_fftplan_t* p) { free(p->c); free(p->s); }

static inline void jp_fft_planned(const jp_fftplan_t* p, double* re, double* im) {
    int n = p->n;
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { double t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (int len = 2; len <= n; len <<= 1) {
        int h = len >> 1, stride = n / len;
        for (int k = 0; k < h; k++) {
            double wr = p->c[k * stride], wi = p->s[k * stride];
            for (int i = k; i < n; i += len) {
                int j = i + h;
                double xr = re[j] * wr - im[j] * wi, xi = re[j] * wi + im[j] * wr;
                re[j] = re[i] - xr; im[j] = im[i] - xi;
                re[i] += xr;        im[i] += xi;
            }
        }
    }
}

/* ---------------- per-harmonic workspace ---------------- */

typedef struct {
    int h;          // harmonic number
    long k0;        // first spectral bin of the band
    int J;          // band width (bins)
    int M;          // time samples (power of 2)
    double* yr; double* yi;   // band transformed back to time: y_m
} jp_hband_t;

static inline int jp_next_pow2(int n) { int m = 64; while (m < n) m <<= 1; return m; }

// y_m = sum_{j<J} X_{k0+j} exp(2 pi i j (m + 1/2) / M)
static inline void jp_hband_init(jp_hband_t* b, const float* Xc, long N, int h, double r0, double Rr, double D) {
    b->h = h;
    double half = h * Rr + h * D + 16.0;
    long k0 = (long)floor(h * r0 - half);
    long k1 = (long)ceil(h * r0 + half);
    if (k0 < 1) k0 = 1;
    if (k1 > N - 1) k1 = N - 1;
    if (k1 <= k0) k1 = k0 + 1;
    b->k0 = k0; b->J = (int)(k1 - k0);
    b->M = jp_next_pow2(b->J + (int)ceil(2.0 * h * D) + 64);
    int M = b->M;
    b->yr = (double*)calloc(M, sizeof(double)); b->yi = (double*)calloc(M, sizeof(double));
    // inverse DFT via conj(FFT(conj(a)))
    for (int j = 0; j < b->J; j++) {
        double xr = Xc[2 * (k0 + j)], xi = Xc[2 * (k0 + j) + 1];
        double ph = M_PI * j / M;                     // half-sample shift
        double c = cos(ph), s = sin(ph);
        double ar = xr * c - xi * s, ai = xr * s + xi * c;
        b->yr[j] = ar; b->yi[j] = -ai;
    }
    jp_fft(b->yr, b->yi, M);
    for (int m = 0; m < M; m++) b->yi[m] = -b->yi[m];
}

static inline void jp_hband_free(jp_hband_t* b) { free(b->yr); free(b->yi); }

// phase (cycles) of the chirp relative to the band start, harmonic h, at u
static inline double jp_chirp_cycles(double rrel, double z, double w, double u) {
    double x = u - 0.5;
    return rrel * u + 0.5 * z * x * x + w * x * x * x / 6.0;
}
static inline double jp_chirp_cycles4(double rrel, double z, double w, double sn, double u) {
    double x = u - 0.5, x2 = x * x;
    return rrel * u + 0.5 * z * x2 + w * x2 * x / 6.0 + sn * x2 * x2 / 24.0;
}

// |S_h|^2 for fundamental parameters (r, z, w): S_h = (1/M) sum_m y_m exp(-2 pi i phi_h(u_m))
static inline double jp_hband_power(const jp_hband_t* b, double r, double z, double w, double sn) {
    int M = b->M, h = b->h;
    double rrel = h * r - b->k0, zh = h * z, wh = h * w, sh = h * sn;
    double sr = 0.0, si = 0.0;
    for (int m = 0; m < M; m++) {
        double u = (m + 0.5) / M;
        double ph = -2.0 * M_PI * jp_chirp_cycles4(rrel, zh, wh, sh, u);
        double c = cos(ph), s = sin(ph);
        sr += b->yr[m] * c - b->yi[m] * s;
        si += b->yr[m] * s + b->yi[m] * c;
    }
    sr /= M; si /= M;
    return sr * sr + si * si;
}

// sum over the band of |A_k|^2 for harmonic h at fundamental (r, z, w) (normalisation; ~1)
static inline double jp_hband_norm(const jp_hband_t* b, double r, double z, double w, double sn) {
    int M = b->M, h = b->h;
    double* ar = (double*)malloc(sizeof(double) * M);
    double* ai = (double*)malloc(sizeof(double) * M);
    double rrel = h * r - b->k0;
    for (int m = 0; m < M; m++) {
        double u = (m + 0.5) / M;
        double ph = 2.0 * M_PI * jp_chirp_cycles4(rrel, h * z, h * w, h * sn, u);
        ar[m] = cos(ph); ai[m] = sin(ph);
    }
    jp_fft(ar, ai, M);   // A_{k0+j} = FFT[j] * exp(-i pi j / M) / M
    double s = 0.0;
    for (int j = 0; j < b->J; j++) s += (ar[j] * ar[j] + ai[j] * ai[j]);
    free(ar); free(ai);
    return s / ((double)M * M);
}

typedef struct { jp_hband_t* bands; int H; int npar; } jp_fitctx_t;

static inline double jp_fit_power(const jp_fitctx_t* f, const double* p) {
    double sn = (f->npar > 3) ? p[3] : 0.0, acc = 0.0;
    for (int i = 0; i < f->H; i++) acc += jp_hband_power(&f->bands[i], p[0], p[1], p[2], sn);
    return acc;
}

/* ---------------- Nelder-Mead (maximise) ---------------- */

static inline void jp_nelder_mead(const jp_fitctx_t* f, double* x, const double* step, int maxit) {
    const int n = f->npar;
    double P[5][4], F[5];
    for (int i = 0; i <= n; i++) {
        for (int d = 0; d < n; d++) P[i][d] = x[d] + ((i == d + 1) ? step[d] : 0.0);
        F[i] = -jp_fit_power(f, P[i]);
    }
    for (int it = 0; it < maxit; it++) {
        for (int i = 0; i <= n; i++) for (int j = i + 1; j <= n; j++) if (F[j] < F[i]) {
            double t = F[i]; F[i] = F[j]; F[j] = t;
            for (int d = 0; d < n; d++) { t = P[i][d]; P[i][d] = P[j][d]; P[j][d] = t; }
        }
        if (fabs(F[n] - F[0]) < 1e-9 * (fabs(F[0]) + 1e-12)) break;
        double c[4] = {0, 0, 0, 0}, xr[4], xe[4], xc[4];
        for (int i = 0; i < n; i++) for (int d = 0; d < n; d++) c[d] += P[i][d] / n;
        for (int d = 0; d < n; d++) xr[d] = c[d] + (c[d] - P[n][d]);
        double fr = -jp_fit_power(f, xr);
        if (fr < F[0]) {
            for (int d = 0; d < n; d++) xe[d] = c[d] + 2.0 * (c[d] - P[n][d]);
            double fe = -jp_fit_power(f, xe);
            if (fe < fr) { memcpy(P[n], xe, sizeof(double) * n); F[n] = fe; } else { memcpy(P[n], xr, sizeof(double) * n); F[n] = fr; }
        } else if (fr < F[n - 1]) {
            memcpy(P[n], xr, sizeof(double) * n); F[n] = fr;
        } else {
            for (int d = 0; d < n; d++) xc[d] = c[d] + 0.5 * (P[n][d] - c[d]);
            double fc = -jp_fit_power(f, xc);
            if (fc < F[n]) { memcpy(P[n], xc, sizeof(double) * n); F[n] = fc; }
            else for (int i = 1; i <= n; i++) {
                for (int d = 0; d < n; d++) P[i][d] = P[0][d] + 0.5 * (P[i][d] - P[0][d]);
                F[i] = -jp_fit_power(f, P[i]);
            }
        }
    }
    int best = 0;
    for (int i = 1; i <= n; i++) if (F[i] < F[best]) best = i;
    for (int d = 0; d < n; d++) x[d] = P[best][d];
}

// Gauss-Jordan inverse of an n x n matrix (n <= 4); returns 1 if singular
static inline int jp_invert(int n, const double A[4][4], double B[4][4]) {
    double a[4][8];
    for (int i = 0; i < n; i++) for (int j = 0; j < 2 * n; j++) a[i][j] = (j < n) ? A[i][j] : (j - n == i);
    for (int col = 0; col < n; col++) {
        int piv = col;
        for (int r = col + 1; r < n; r++) if (fabs(a[r][col]) > fabs(a[piv][col])) piv = r;
        if (!(fabs(a[piv][col]) > 1e-300)) return 1;
        if (piv != col) for (int j = 0; j < 2 * n; j++) { double t = a[col][j]; a[col][j] = a[piv][j]; a[piv][j] = t; }
        double d = a[col][col];
        for (int j = 0; j < 2 * n; j++) a[col][j] /= d;
        for (int r = 0; r < n; r++) if (r != col) {
            double fct = a[r][col];
            for (int j = 0; j < 2 * n; j++) a[r][j] -= fct * a[col][j];
        }
    }
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) B[i][j] = a[i][j + n];
    return 0;
}

/* ---------------- the refinement ---------------- */

// Xc: normalised complex spectrum (2N floats). r0: incoherent fundamental estimate.
// Search: r in r0 +- Rr, |z| <= zmax, |w| <= wmax. H harmonics.
static inline void jp_refine_candidate(const float* Xc, long N, double r0, int H, int zmax, int wmax, int fit_snap, jp_refined_t* out) {
    // max drift half-range (bins) of the fundamental: |z_mid| <= zmax + wmax/2 for |z_start| <= zmax
    const double D = 0.5 * (zmax + 0.5 * wmax) + 0.125 * wmax;
    const double Rr = 0.5 * D + 40.0;               // fundamental search half-window around r0
    jp_hband_t bands[JP_MAX_HARM];
    for (int h = 1; h <= H; h++) jp_hband_init(&bands[h - 1], Xc, N, h, r0, Rr, D);
    jp_fitctx_t fc = { bands, H, fit_snap ? 4 : 3 };
    const int np = fc.npar;

    // ---- coarse grid: dz = 2, dw = 20, r on a half-bin grid (one FFT per harmonic per (z, w))
    int nz = 2 * (zmax / 2) + 1, nw = (wmax > 0) ? 2 * (wmax / 20) + 1 : 1;
    int nr = (int)(4.0 * Rr) + 1;                   // half-bin fundamental grid
    double rstart = floor(2.0 * (r0 - Rr)) / 2.0;
    double bestP = -1.0, bz = 0.0, bw = 0.0, br = r0;
    jp_fftplan_t plans[JP_MAX_HARM];
    double* gr = NULL; double* gi = NULL;
    int Lmax2 = 0;
    for (int hb = 0; hb < H; hb++) { jp_fftplan_init(&plans[hb], 2 * bands[hb].M); if (2 * bands[hb].M > Lmax2) Lmax2 = 2 * bands[hb].M; }
    gr = (double*)malloc(sizeof(double) * Lmax2); gi = (double*)malloc(sizeof(double) * Lmax2);
    double* acc = (double*)malloc(sizeof(double) * nr);
    for (int iz = 0; iz < nz; iz++) for (int iw = 0; iw < nw; iw++) {
        // grid over the user's space: z_start in [-zmax, zmax] (step 2), w (step 20); fit in z_mid
        double w = (wmax > 0) ? -20.0 * (wmax / 20) + 20.0 * iw : 0.0;
        double z = -2.0 * (zmax / 2) + 2.0 * iz + 0.5 * w;
        for (int ir = 0; ir < nr; ir++) acc[ir] = 0.0;
        for (int hb = 0; hb < H; hb++) {
            const jp_hband_t* b = &bands[hb];
            int M = b->M, L = 2 * M, h = b->h;
            for (int m = M; m < L; m++) { gr[m] = 0.0; gi[m] = 0.0; }
            for (int m = 0; m < M; m++) {
                double u = (m + 0.5) / M;
                double ph = -2.0 * M_PI * jp_chirp_cycles(0.0, h * z, h * w, u);
                double c = cos(ph), s = sin(ph);
                gr[m] = b->yr[m] * c - b->yi[m] * s;
                gi[m] = b->yr[m] * s + b->yi[m] * c;
            }
            jp_fft_planned(&plans[hb], gr, gi);   // index n -> r' = n/2 (times a unit-modulus half-sample phase)
            for (int ir = 0; ir < nr; ir++) {
                double r = rstart + 0.5 * ir;
                double rrel = h * r - b->k0;
                long n = lround(2.0 * rrel);
                if (n < 0 || n >= L) continue;
                double pr = gr[n] / M, pi = gi[n] / M;
                acc[ir] += pr * pr + pi * pi;
            }
        }
        for (int ir = 0; ir < nr; ir++) if (acc[ir] > bestP) { bestP = acc[ir]; br = rstart + 0.5 * ir; bz = z; bw = w; }
    }
    free(acc); free(gr); free(gi);
    for (int hb = 0; hb < H; hb++) jp_fftplan_free(&plans[hb]);

    // ---- continuous refinement: (r, z, w) first, then (r, z, w[, s])
    double x[4] = { br, bz, bw, 0.0 };
    {
        jp_fitctx_t f3 = fc; f3.npar = 3;
        const double st1[4] = { 0.25, 1.0, 10.0, 0 }, st2[4] = { 0.05, 0.2, 2.0, 0 };
        jp_nelder_mead(&f3, x, st1, 400);
        jp_nelder_mead(&f3, x, st2, 400);
    }
    if (np == 4) {
        const double st3[4] = { 0.05, 0.2, 2.0, 10.0 }, st4[4] = { 0.02, 0.1, 1.0, 3.0 };
        jp_nelder_mead(&fc, x, st3, 800);
        jp_nelder_mead(&fc, x, st4, 800);
    }

    // ---- normalisation and power
    double P = 0.0;
    for (int hb = 0; hb < H; hb++) {
        double nrm = jp_hband_norm(&bands[hb], x[0], x[1], x[2], x[3]);
        P += jp_hband_power(&bands[hb], x[0], x[1], x[2], x[3]) / (nrm > 1e-12 ? nrm : 1.0);
    }

    // ---- Hessian of the power (normalisation is ~1 and nearly constant)
    const double hs[4] = { 0.02, 0.1, 1.0, 10.0 };
    double Hm[4][4], negH[4][4], Cv[4][4];
    double f0 = jp_fit_power(&fc, x);
    double scale = (f0 > 0.0) ? P / f0 : 1.0;
    for (int i = 0; i < np; i++) for (int j = i; j < np; j++) {
        double xp[4];
        if (i == j) {
            memcpy(xp, x, sizeof(xp)); xp[i] += hs[i]; double fp = jp_fit_power(&fc, xp);
            memcpy(xp, x, sizeof(xp)); xp[i] -= hs[i]; double fm = jp_fit_power(&fc, xp);
            Hm[i][i] = scale * (fp - 2.0 * f0 + fm) / (hs[i] * hs[i]);
        } else {
            double v[4]; int k = 0;
            for (int si = -1; si <= 1; si += 2) for (int sj = -1; sj <= 1; sj += 2) {
                memcpy(xp, x, sizeof(xp)); xp[i] += si * hs[i]; xp[j] += sj * hs[j];
                v[k++] = jp_fit_power(&fc, xp);
            }
            Hm[i][j] = Hm[j][i] = scale * (v[3] - v[1] - v[2] + v[0]) / (4.0 * hs[i] * hs[j]);
        }
    }
    for (int i = 0; i < np; i++) for (int j = 0; j < np; j++) negH[i][j] = -Hm[i][j];
    int bad = jp_invert(np, negH, Cv);
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) out->cov[i][j] = (i < np && j < np && !bad) ? 2.0 * Cv[i][j] : (i < np && j < np ? NAN : 0.0);
    out->npar = np;
    out->r = x[0]; out->z = x[1]; out->w = x[2]; out->s = (np == 4) ? x[3] : 0.0;
    out->er = (!bad && out->cov[0][0] > 0) ? sqrt(out->cov[0][0]) : NAN;
    out->ez = (!bad && out->cov[1][1] > 0) ? sqrt(out->cov[1][1]) : NAN;
    out->ew = (!bad && out->cov[2][2] > 0) ? sqrt(out->cov[2][2]) : NAN;
    out->es = (np == 4 && !bad && out->cov[3][3] > 0) ? sqrt(out->cov[3][3]) : NAN;
    out->power = P;
    out->nharm = H;
    out->sigma_coh = jp_equivalent_gaussian_sigma(jp_log_gammaq((double)H, 0.5 * P));
    for (int hb = 0; hb < H; hb++) jp_hband_free(&bands[hb]);
}

/* ---------------- physical parameters (at the START of the observation) ---------------- */
//
// The fit is done at mid-observation (x = u - 1/2): r(x) = r + z x + w x^2/2 + s x^3/6.
// At the start (x = -1/2):  r0 = r - z/2 + w/8 - s/48,  z0 = z - w/2 + s/8,  w0 = w - s/2.
// Then f = r0/T, fdot = z0/T^2, fddot = w0/T^3, a = c fdot/f, j = c (fddot/f - fdot^2/f^2).
// Errors: numerical Jacobian of these functions times the full (r, z, w[, s]) covariance.

typedef struct {
    double v[8];   // r0, z0, w0, s, f, fdot, fddot, ... see JP_PH_*
    double e[8];
} jp_phys_t;
enum { JP_PH_R0 = 0, JP_PH_Z0, JP_PH_W0, JP_PH_S, JP_PH_ACC, JP_PH_JERK, JP_PH_N = 6 };

static inline void jp_phys_eval(const double p[4], double T, double out[JP_PH_N]) {
    const double c = JP_SPEED_OF_LIGHT;
    double r0 = p[0] - 0.5 * p[1] + 0.125 * p[2] - p[3] / 48.0;
    double z0 = p[1] - 0.5 * p[2] + 0.125 * p[3];
    double w0 = p[2] - 0.5 * p[3];
    out[JP_PH_R0] = r0; out[JP_PH_Z0] = z0; out[JP_PH_W0] = w0; out[JP_PH_S] = p[3];
    out[JP_PH_ACC] = c * z0 / (T * r0);
    out[JP_PH_JERK] = c * (w0 / (T * T * r0) - z0 * z0 / (T * T * r0 * r0));
}

static inline void jp_physical(const jp_refined_t* r, double T, jp_phys_t* ph) {
    double p[4] = { r->r, r->z, r->w, r->s }, base[JP_PH_N], J[JP_PH_N][4];
    const double hs[4] = { 1e-3, 1e-3, 1e-2, 1e-2 };
    jp_phys_eval(p, T, base);
    for (int k = 0; k < 4; k++) {
        double pp[4], pm[4], vp[JP_PH_N], vm[JP_PH_N];
        memcpy(pp, p, sizeof(p)); memcpy(pm, p, sizeof(p)); pp[k] += hs[k]; pm[k] -= hs[k];
        jp_phys_eval(pp, T, vp); jp_phys_eval(pm, T, vm);
        for (int i = 0; i < JP_PH_N; i++) J[i][k] = (vp[i] - vm[i]) / (2.0 * hs[k]);
    }
    for (int i = 0; i < JP_PH_N; i++) {
        double var = 0.0;
        for (int a = 0; a < r->npar; a++) for (int b = 0; b < r->npar; b++) var += J[i][a] * r->cov[a][b] * J[i][b];
        ph->v[i] = base[i];
        ph->e[i] = (var >= 0.0) ? sqrt(var) : NAN;
    }
}

/* ---------------- driver: cluster candidates, refine, write ---------------- */

// Candidates must be sorted by sigma (descending). Keeps the best candidate per frequency
// cluster (within the refinement window of an already kept one, any harmonic), refines up to
// max_refine of them in parallel, writes <outname> and returns the number refined.
static inline int jp_refine_and_write(const char* outname, const jp_candidate_t* cands, long ncands, int max_refine,
                                      const float* Xc, long N, int zmax, int wmax, double T, int fit_snap) {
    if (max_refine <= 0 || ncands == 0) return 0;
    const double D = 0.5 * (zmax + 0.5 * wmax) + 0.125 * wmax, Rr = 0.5 * D + 40.0;
    long* pick = (long*)malloc(sizeof(long) * (max_refine > 0 ? max_refine : 1));
    int np = 0;
    for (long i = 0; i < ncands && np < max_refine; i++) {
        int dup = 0;
        for (int k = 0; k < np; k++) if (fabs(cands[pick[k]].r - cands[i].r) < Rr) { dup = 1; break; }
        if (!dup) pick[np++] = i;
    }
    jp_refined_t* res = (jp_refined_t*)calloc(np, sizeof(jp_refined_t));
    #pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < np; k++) {
        const jp_candidate_t* c = &cands[pick[k]];
        jp_refine_candidate(Xc, N, c->r, c->harmonic, zmax, wmax, fit_snap, &res[k]);
        res[k].sigma_incoh = c->sigma; res[k].r_incoh = c->r; res[k].z_incoh = c->z; res[k].w_incoh = c->w;
        res[k].template_id = c->template_id;
    }
    FILE* f = fopen(outname, "w");
    if (!f) { fprintf(stderr, "Could not open %s\n", outname); free(pick); free(res); return 0; }
    fprintf(f, "# Jerk PULSCAN v%s coherent refinement. Errors are 1-sigma (from the curvature of the coherent power, full covariance).\n", JP_VERSION);
    fprintf(f, "# frequency, z (= fdot T^2), w (= fddot T^3), fdot, fddot, acceleration and jerk are at the START of the observation;\n");
    fprintf(f, "# rbin_mid is the mid-observation Fourier bin (same reference as the .jpulscand rbin). snap = fdddot T^4 only with -refinesnap.\n");
    fprintf(f, "# acceleration = c*fdot/f ; jerk = d(acceleration)/dt = c*(fddot/f - fdot^2/f^2) ; coh_power summed over 'harm' harmonics (noise mean 2*harm)\n");
    fprintf(f, "%10s %10s %10s %16s %10s %13s %12s %10s %11s %10s %11s %10s %14s %11s %14s %11s %14s %11s %14s %11s %10s %10s %9s %5s %6s %12s %10s\n",
            "sigma", "coh_power", "coh_sigma", "frequency_hz", "freq_err", "period_ms", "rbin_mid", "rbin_err",
            "z", "z_err", "w", "w_err", "accel_m_s2", "accel_err", "jerk_m_s3", "jerk_err",
            "fdot_hz_s", "fdot_err", "fddot_hz_s2", "fddot_err", "z_incoh", "w_incoh", "rbin_inc", "harm", "tmpl", "snap", "snap_err");
    for (int k = 0; k < np; k++) {
        jp_phys_t p; jp_physical(&res[k], T, &p);
        double fr = p.v[JP_PH_R0] / T, efr = p.e[JP_PH_R0] / T;
        fprintf(f, "%10.4f %10.3f %10.4f %16.9f %10.3e %13.9f %12.3f %10.3e %11.4f %10.3e %11.3f %10.3e %14.6f %11.4e %14.6e %11.4e %14.6e %11.4e %14.6e %11.4e %10.1f %10.1f %9.2f %5d %6d %12.3f %10.3e\n",
                res[k].sigma_incoh, res[k].power, res[k].sigma_coh, fr, efr, 1000.0 / fr, res[k].r, res[k].er,
                p.v[JP_PH_Z0], p.e[JP_PH_Z0], p.v[JP_PH_W0], p.e[JP_PH_W0],
                p.v[JP_PH_ACC], p.e[JP_PH_ACC], p.v[JP_PH_JERK], p.e[JP_PH_JERK],
                p.v[JP_PH_Z0] / (T * T), p.e[JP_PH_Z0] / (T * T), p.v[JP_PH_W0] / (T * T * T), p.e[JP_PH_W0] / (T * T * T),
                res[k].z_incoh, res[k].w_incoh, res[k].r_incoh, res[k].nharm, res[k].template_id,
                res[k].s, res[k].es);
    }
    fclose(f);
    free(pick); free(res);
    return np;
}

#endif // JERK_REFINE_H
