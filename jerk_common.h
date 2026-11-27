// Jerk PULSCAN v2 - shared host code (C99, also compiles as C++ for nvcc)
//
// Used by jerk_pulscan.c (CPU/OpenMP) and jerk_pulscan_gpu.cu (CUDA).
//
// What changed from v1 (see README):
//   * templates are parameterised by the MID-OBSERVATION fdot (z = z_mid) and fddot (w);
//     z_mid >= 0 is then exactly one half of the time-reversal symmetry, so the bank has
//     no redundant half and no coverage gap (v1 used start-of-observation z >= 0)
//   * the w = 0 row is always present and is exactly PULSCAN's boxcar of width z+1
//   * w != 0 kernels are a layer cake of the TRUE expected power profile (FFT of a
//     noiseless chirp, averaged over the unknown sub-bin offset), with the level
//     scaling chosen per template to maximise the matched-filter efficiency
//   * identical kernels are removed
//   * the tail probability of a weighted boxcar sum uses a saddlepoint approximation
//     (Barndorff-Nielsen r*), exact gamma tail for single-weight kernels
//   * the number of independent trials is calibrated on simulated noise (cached), and a
//     "two-look" rule guarantees PULSCAN templates are scored with PULSCAN-only trials
//
// Based on PULSCAN by J. White, K. Adamek, J. Roy, S. Ransom, W. Armour (2023)

#ifndef JERK_COMMON_H
#define JERK_COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <sys/stat.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define JP_VERSION "3.0"
#define JP_SPEED_OF_LIGHT 299792458.0
#define JP_MAX_LINE 65536
#define JP_MAX_HARM 16
#define JP_MAX_WEIGHTS 64

// ANSI colour codes (same as PULSCAN)
#define RESET    "\033[0m"
#define RED      "\033[31m"
#define GREEN    "\033[32m"
#define YELLOW   "\033[33m"
#define BLUE     "\033[34m"
#define MAGENTA  "\033[35m"
#define FLASHING "\033[5m"
#define BOLD     "\033[1m"
#define ITALIC   "\033[3m"

/* ------------------------------------------------------------------------- */
/*  Data structures                                                          */
/* ------------------------------------------------------------------------- */

// One boxcar: kernel bin d (0 <= d < length) gets +weight if start <= d < start+width.
typedef struct {
    int   start;
    int   width;
    float weight;
} jp_box_t;

typedef struct {
    double z;            // fdot * T^2 at MID-observation (z_mid)
    double w;            // fddot * T^3
    int    length;       // kernel length in bins
    int    nbox;         // number of boxcars after merging identical ones
    int    first_box;    // index into the global box array
    int    is_pulscan;   // 1 = w = 0 row: PULSCAN's plain boxcar of width z+1
    double s1, s2;       // sum K, sum K^2
    double rmid_offset;  // E[r(T/2)] relative to kernel bin 0
    double eta;          // matched-filter efficiency vs the true response (diagnostic, 0 if unknown)
    int    nw;           // number of distinct non-zero kernel values
    double wval[JP_MAX_WEIGHTS];  // distinct kernel values
    double wcnt[JP_MAX_WEIGHTS];  // number of bins with that value
} jp_template_t;

typedef struct {
    jp_template_t* templates;
    jp_box_t*      boxes;
    int            ntemplates;
    int            nboxes_total;
    int            npulscan;       // templates with is_pulscan = 1
    int            max_length;
    int            max_nbox;
    int            nremoved;       // duplicates removed at build time
    // trials per spectral bin for each harmonic stage (index 1..16)
    //   all: minimum p over the whole bank;  pul: minimum p over the PULSCAN (w=0) templates only
    int            trials_mode;    // 0 = calibrated, 1 = PULSCAN analytic (zmax/6.95 x n_w, v1-compatible)
    double         trials_all[JP_MAX_HARM + 1];
    double         trials_pul[JP_MAX_HARM + 1];
    int            have_trials[JP_MAX_HARM + 1];
    double         analytic_factor;  // used for trials_mode 1
    uint64_t       hash;
} jp_template_bank_t;

typedef struct {
    double sigma;
    double power;      // chi^2-equivalent power y/c, c = S2/S1 (= PULSCAN power for w = 0)
    double r;          // Fourier bin at mid-observation (fundamental)
    long   index;
    double z;
    double w;
    int    harmonic;
    int    template_id;
} jp_candidate_t;

/* ------------------------------------------------------------------------- */
/*  Tail probabilities                                                       */
/* ------------------------------------------------------------------------- */

// log Q(a, x), Q = upper regularised incomplete gamma (log space; NR 6.2)
static inline double jp_log_gammaq(double a, double x) {
    if (x <= 0.0) return 0.0;
    double gln = lgamma(a);
    if (x < a + 1.0) {
        double ap = a, del = 1.0 / a, sum = del;
        for (int n = 0; n < 1000000; n++) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (fabs(del) < fabs(sum) * 1e-16) break;
        }
        double P = exp(log(sum) - x + a * log(x) - gln);
        if (P >= 1.0) return -INFINITY;
        return log1p(-P);
    } else {
        const double tiny = 1e-300;
        double b = x + 1.0 - a, c = 1.0 / tiny, d = 1.0 / b, h = d;
        for (int i = 1; i < 1000000; i++) {
            double an = -i * (i - a);
            b += 2.0;
            d = an * d + b; if (fabs(d) < tiny) d = tiny;
            c = b + an / c; if (fabs(c) < tiny) c = tiny;
            d = 1.0 / d;
            double del = d * c;
            h *= del;
            if (fabs(del - 1.0) < 1e-15) break;
        }
        return log(h) - x + a * log(x) - gln;
    }
}

// log of the standard normal upper tail, accurate for all x
static inline double jp_log_norm_sf(double x) {
    if (x < 8.0) return log(0.5 * erfc(x / sqrt(2.0)));
    double x2 = x * x;
    double s = 1.0 - 1.0 / x2 + 3.0 / (x2 * x2) - 15.0 / (x2 * x2 * x2) + 105.0 / (x2 * x2 * x2 * x2);
    return -0.5 * x2 - log(x) - 0.5 * log(2.0 * M_PI) + log(s);
}

// log P(Y > y) for Y = sum_j a_j * Gamma(shape k_j, scale 2) (a weighted sum of chi^2).
// Single weight: exact. Otherwise Barndorff-Nielsen r* saddlepoint (relative error in p of
// order 1e-2 or better in the far tail; validated against Monte Carlo in testing/).
static inline double jp_logsf_weighted(double y, const double* a, const double* k, int n) {
    if (y <= 0.0) return 0.0;
    if (n == 1) return jp_log_gammaq(k[0], y / (2.0 * a[0]));
    double mean = 0.0, var = 0.0, amax = 0.0;
    for (int j = 0; j < n; j++) { mean += 2.0 * a[j] * k[j]; var += 4.0 * a[j] * a[j] * k[j]; if (a[j] > amax) amax = a[j]; }
    if (y <= mean + 1e-3 * sqrt(var)) {
        // body of the distribution (never significant): Welch-Satterthwaite is adequate here
        double S1 = 0, S2 = 0, D = 0;
        for (int j = 0; j < n; j++) { S1 += a[j] * k[j]; S2 += a[j] * a[j] * k[j]; D += k[j]; }
        double c = S2 / S1, nu = 2.0 * S1 * S1 / S2;
        return jp_log_gammaq(0.5 * nu, 0.5 * y / c);
    }
    // solve K'(s) = y on (0, 1/(2 amax)); K'(s) = sum 2 a k / (1 - 2 a s), increasing
    double hi = 1.0 / (2.0 * amax), lo = 0.0, s = 0.5 * hi;
    for (int it = 0; it < 200; it++) {
        double K1 = 0.0, K2 = 0.0;
        for (int j = 0; j < n; j++) {
            double q = 1.0 / (1.0 - 2.0 * a[j] * s);
            K1 += 2.0 * a[j] * k[j] * q;
            K2 += 4.0 * a[j] * a[j] * k[j] * q * q;
        }
        double f = K1 - y;
        if (f > 0) hi = s; else lo = s;
        double sn = s - f / K2;                       // Newton
        if (!(sn > lo && sn < hi)) sn = 0.5 * (lo + hi);  // safeguard
        if (fabs(sn - s) <= 1e-15 * fabs(s) + 1e-300) { s = sn; break; }
        s = sn;
    }
    double K = 0.0, K2 = 0.0;
    for (int j = 0; j < n; j++) {
        double t = 1.0 - 2.0 * a[j] * s;
        K -= k[j] * log(t);
        K2 += 4.0 * a[j] * a[j] * k[j] / (t * t);
    }
    double wsq = 2.0 * (s * y - K);
    if (wsq <= 0.0) return log(0.5);
    double wv = sqrt(wsq), uv = s * sqrt(K2);
    double rstar = wv + log(uv / wv) / wv;
    return jp_log_norm_sf(rstar);
}

// Single-trial log p of a template output y at harmonic stage H (each X bin = D = H(H+1)/2 powers)
static inline double jp_template_logp(double y, const jp_template_t* t, int harmonic) {
    double D = 0.5 * harmonic * (harmonic + 1);
    double k[JP_MAX_WEIGHTS];
    for (int j = 0; j < t->nw; j++) k[j] = D * t->wcnt[j];
    return jp_logsf_weighted(y, t->wval, k, t->nw);
}

static inline double jp_extended_equiv_gaussian_sigma(double logp) {
    double t, num, denom;
    t = sqrt(-2.0 * logp);
    num = 2.515517 + t * (0.802853 + t * 0.010328);
    denom = 1.0 + t * (1.432788 + t * (0.189269 + t * 0.001308));
    return t - num / denom;
}

// x such that the upper Gaussian tail Q(x) = q (Acklam + one Halley step). Thread-safe.
static inline double jp_inverse_normal_upper(double q) {
    static const double a[6] = {-3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
                                 1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00};
    static const double b[5] = {-5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
                                 6.680131188771972e+01, -1.328068155288572e+01};
    static const double c[6] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                                -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00};
    static const double d[4] = { 7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,
                                 3.754408661907416e+00};
    double p = q, x, r;
    if (p < 0.02425) {
        r = sqrt(-2.0 * log(p));
        x = (((((c[0]*r + c[1])*r + c[2])*r + c[3])*r + c[4])*r + c[5]) /
            ((((d[0]*r + d[1])*r + d[2])*r + d[3])*r + 1.0);
    } else if (p <= 1.0 - 0.02425) {
        double s = p - 0.5;
        r = s * s;
        x = (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * s /
            (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0);
    } else {
        r = sqrt(-2.0 * log1p(-p));
        x = -(((((c[0]*r + c[1])*r + c[2])*r + c[3])*r + c[4])*r + c[5]) /
             ((((d[0]*r + d[1])*r + d[2])*r + d[3])*r + 1.0);
    }
    double e = 0.5 * erfc(-x / sqrt(2.0)) - p;
    double u = e * sqrt(2.0 * M_PI) * exp(0.5 * x * x);
    x = x - u / (1.0 + 0.5 * x * u);
    return -x;
}

static inline double jp_equivalent_gaussian_sigma(double logp) {
    double x;
    if (logp >= log(0.5)) return 0.0;
    if (logp < -600.0) x = jp_extended_equiv_gaussian_sigma(logp);
    else               x = jp_inverse_normal_upper(exp(logp));
    return (x < 0.0) ? 0.0 : x;
}

// log of the number of trials a candidate from template t is charged with (harmonic H, N_h bins)
static inline double jp_log_trials(const jp_template_bank_t* bank, const jp_template_t* t, int H, long N_h) {
    if (bank->trials_mode == 1) return log((double)N_h * bank->analytic_factor);
    int two_looks = (bank->npulscan > 0 && bank->npulscan < bank->ntemplates);
    double per_bin = t->is_pulscan ? bank->trials_pul[H] : bank->trials_all[H];
    if (per_bin < 1e-6) per_bin = 1e-6;
    return log((double)N_h * per_bin) + (two_looks ? log(2.0) : 0.0);
}

// Trials-corrected sigma of a candidate
static inline double jp_candidate_sigma(double y, const jp_template_bank_t* bank, const jp_template_t* t, int H, long N_h) {
    if (y <= 0.0) return 0.0;
    return jp_equivalent_gaussian_sigma(jp_template_logp(y, t, H) + jp_log_trials(bank, t, H, N_h));
}

// Smallest y with sigma >= threshold (bisection); used to screen per-chunk maxima.
static inline double jp_power_threshold(const jp_template_bank_t* bank, const jp_template_t* t, int H, long N_h, double sig) {
    double D = 0.5 * H * (H + 1);
    double lo = 0.0, hi = 2.0 * D * t->s1;
    if (hi <= 0.0) hi = 1.0;
    int guard = 0;
    while (jp_candidate_sigma(hi, bank, t, H, N_h) < sig && guard < 200) { lo = hi; hi *= 1.5; guard++; }
    for (int it = 0; it < 60; it++) {
        double mid = 0.5 * (lo + hi);
        if (jp_candidate_sigma(mid, bank, t, H, N_h) < sig) lo = mid; else hi = mid;
    }
    return lo;
}

/* ------------------------------------------------------------------------- */
/*  FFT (iterative radix-2, double)                                          */
/* ------------------------------------------------------------------------- */

static inline void jp_fft(double* re, double* im, int n) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { double t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (int len = 2; len <= n; len <<= 1) {
        double ang = -2.0 * M_PI / len;
        int h = len >> 1;
        for (int k = 0; k < h; k++) {
            double wr = cos(ang * k), wi = sin(ang * k);
            for (int i = k; i < n; i += len) {
                int j = i + h;
                double xr = re[j] * wr - im[j] * wi, xi = re[j] * wi + im[j] * wr;
                re[j] = re[i] - xr; im[j] = im[i] - xi;
                re[i] += xr;        im[i] += xi;
            }
        }
    }
}

/* ------------------------------------------------------------------------- */
/*  Templates                                                                */
/* ------------------------------------------------------------------------- */

// Kernel moments, distinct values and length, from the boxes
static inline void jp_template_moments(jp_template_t* t, const jp_box_t* boxes) {
    int L = 0;
    for (int b = 0; b < t->nbox; b++) { int e = boxes[b].start + boxes[b].width; if (e > L) L = e; }
    double* K = (double*)calloc(L > 0 ? L : 1, sizeof(double));
    for (int b = 0; b < t->nbox; b++)
        for (int d = boxes[b].start; d < boxes[b].start + boxes[b].width; d++) K[d] += boxes[b].weight;
    double s1 = 0.0, s2 = 0.0;
    t->nw = 0;
    for (int d = 0; d < L; d++) {
        s1 += K[d]; s2 += K[d] * K[d];
        if (K[d] <= 0.0) continue;
        int j;
        for (j = 0; j < t->nw; j++) if (t->wval[j] == K[d]) break;
        if (j == t->nw && t->nw < JP_MAX_WEIGHTS) { t->wval[j] = K[d]; t->wcnt[j] = 0; t->nw++; }
        if (j < JP_MAX_WEIGHTS) t->wcnt[j] += 1.0;
    }
    t->s1 = s1; t->s2 = s2;
    if (L > t->length) t->length = L;
    free(K);
}

// Layer cake of levels q[0..n): level k = convex hull of {q >= k}; identical levels merged
static inline int jp_layer_cake(const int* q, int n, int nbox, jp_box_t* out) {
    int nb = 0;
    for (int k = 1; k <= nbox; k++) {
        int s = -1, e = -1;
        for (int d = 0; d < n; d++) if (q[d] >= k) { if (s < 0) s = d; e = d; }
        if (s < 0) break;
        if (nb > 0 && out[nb - 1].start == s && out[nb - 1].width == e - s + 1) out[nb - 1].weight += 1.0f;
        else { out[nb].start = s; out[nb].width = e - s + 1; out[nb].weight = 1.0f; nb++; }
    }
    return nb;
}

// Expected power profile of a chirp with mid-observation drift z (bins) and w, averaged over the
// unknown sub-bin offset:  S_j = integral_{j-1}^{j} |A(f)|^2 df,  f = bin offset from r_mid,
//   A(f) = int_0^1 exp(2 pi i [z x^2/2 + w x^3/6] - 2 pi i f u) du,  x = u - 1/2.
// Returns S (malloc'd) for j = j0 .. j0+n-1.
static inline double* jp_true_profile(double z, double w, int* j0_out, int* n_out) {
    const int P = 8;  // frequency oversampling (1/8 bin)
    double maxoff = fabs(z) * 0.5 + fabs(w) * 0.125;
    int M = 64;
    while (M < 4.0 * maxoff + 64.0) M <<= 1;
    int L = M * P;
    double* re = (double*)calloc(L, sizeof(double));
    double* im = (double*)calloc(L, sizeof(double));
    for (int m = 0; m < M; m++) {
        double x = ((double)m + 0.5) / M - 0.5;
        double ph = 2.0 * M_PI * (0.5 * z * x * x + w * x * x * x / 6.0);
        re[m] = cos(ph); im[m] = sin(ph);
    }
    jp_fft(re, im, L);
    // |A|^2 on the fine grid f = k/P, k in (-L/2, L/2]
    int jlo = -M / 2 + 1, jhi = M / 2 - 1;
    int n = jhi - jlo + 1;
    double* S = (double*)calloc(n, sizeof(double));
    for (int j = jlo; j <= jhi; j++) {
        double acc = 0.0;
        for (int s = 0; s <= P; s++) {
            int k = (j - 1) * P + s;
            int kk = (k % L + L) % L;
            double p = re[kk] * re[kk] + im[kk] * im[kk];
            acc += (s == 0 || s == P) ? 0.5 * p : p;     // trapezoid over [j-1, j]
        }
        S[j - jlo] = acc / P;
    }
    free(re); free(im);
    *j0_out = jlo; *n_out = n;
    return S;
}

// Build one template. w == 0 -> PULSCAN boxcar (width z+1). Otherwise layer cake of the true profile
// with the scaling (alpha, rounding offset) that maximises the efficiency against that profile.
static inline int jp_build_template(double z, double w, int nbox, jp_template_t* t, jp_box_t* boxes_out) {
    memset(t, 0, sizeof(*t));
    t->z = z; t->w = w;
    if (w == 0.0) {
        int width = (int)floor(z + 1e-9) + 1;
        boxes_out[0].start = 0; boxes_out[0].width = width; boxes_out[0].weight = (float)nbox;
        // weight nbox (not 1) keeps the kernel on the same integer scale as the jerk templates;
        // a constant factor changes neither the statistic nor the sigma
        t->nbox = 1; t->length = width; t->is_pulscan = 1;
        t->rmid_offset = 0.5 * z + 0.5;
        t->eta = 0.0;
        return 1;
    }
    int j0, n;
    double* S = jp_true_profile(z, w, &j0, &n);
    double Smax = 0.0, SS = 0.0;
    for (int i = 0; i < n; i++) { if (S[i] > Smax) Smax = S[i]; SS += S[i] * S[i]; }
    // trim the far sidelobes
    int first = 0, last = n - 1;
    while (first < n - 1 && S[first] < 1e-3 * Smax) first++;
    while (last > first && S[last] < 1e-3 * Smax) last--;
    int len = last - first + 1;
    int* q = (int*)malloc(sizeof(int) * len);
    jp_box_t tmp[JP_MAX_WEIGHTS];
    static const double alphas[] = {1.0, 0.85, 0.7, 0.55, 0.4, 0.3};
    static const double offs[] = {0.5, 0.3};
    double best_eta = -1.0; int best_nb = 0;
    jp_box_t best[JP_MAX_WEIGHTS];
    for (int ia = 0; ia < 6; ia++) for (int io = 0; io < 2; io++) {
        double scale = alphas[ia] * Smax;
        for (int d = 0; d < len; d++) {
            double v = S[first + d] / scale; if (v > 1.0) v = 1.0;
            int qq = (int)floor(nbox * v + offs[io]);
            q[d] = qq < 0 ? 0 : (qq > nbox ? nbox : qq);
        }
        int nb = jp_layer_cake(q, len, nbox, tmp);
        if (nb == 0) continue;
        // efficiency against the full profile
        double KS = 0.0, KK = 0.0;
        for (int d = 0; d < len; d++) {
            double K = 0.0;
            for (int b = 0; b < nb; b++) if (d >= tmp[b].start && d < tmp[b].start + tmp[b].width) K += tmp[b].weight;
            KS += K * S[first + d]; KK += K * K;
        }
        double eta = KS / sqrt(KK * SS);
        if (eta > best_eta + 1e-12) { best_eta = eta; best_nb = nb; memcpy(best, tmp, sizeof(jp_box_t) * nb); }
    }
    // shift so the kernel starts at bin 0
    int smin = len;
    for (int b = 0; b < best_nb; b++) if (best[b].start < smin) smin = best[b].start;
    for (int b = 0; b < best_nb; b++) { boxes_out[b] = best[b]; boxes_out[b].start -= smin; }
    int jfirst = j0 + first + smin;   // j of kernel bin 0
    t->nbox = best_nb;
    t->length = 0;
    t->rmid_offset = -(double)jfirst + 0.5;
    t->eta = best_eta;
    free(q); free(S);
    return best_nb;
}

static inline uint64_t jp_fnv1a(uint64_t h, const void* data, size_t n) {
    const unsigned char* p = (const unsigned char*)data;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

static inline uint64_t jp_template_hash(const jp_template_t* t, const jp_box_t* bx) {
    uint64_t h = 1469598103934665603ULL;
    for (int b = 0; b < t->nbox; b++) {
        h = jp_fnv1a(h, &bx[b].start, sizeof(int));
        h = jp_fnv1a(h, &bx[b].width, sizeof(int));
        h = jp_fnv1a(h, &bx[b].weight, sizeof(float));
    }
    return h;
}

static inline void jp_bank_finalise(jp_template_bank_t* bank) {
    bank->max_length = 1; bank->max_nbox = 1; bank->npulscan = 0;
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < bank->ntemplates; i++) {
        jp_template_t* t = &bank->templates[i];
        jp_template_moments(t, bank->boxes + t->first_box);
        if (t->length > bank->max_length) bank->max_length = t->length;
        if (t->nbox > bank->max_nbox) bank->max_nbox = t->nbox;
        bank->npulscan += t->is_pulscan;
        uint64_t th = jp_template_hash(t, bank->boxes + t->first_box);
        h = jp_fnv1a(h, &th, sizeof(th));
        h = jp_fnv1a(h, &t->is_pulscan, sizeof(int));
    }
    bank->hash = h;
}

// (z_mid, w) grid: z = 0, zstep, ... <= zmax; w = k*wstep, |k*wstep| <= wmax (always contains w = 0).
// Templates are built in parallel, then identical kernels are removed (first occurrence kept,
// PULSCAN rows first so they are never removed in favour of a jerk template).
static int jp_cmp_double(const void* a, const void* b) {
    double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

// Search space (user-facing, as in v1): z_start = fdot T^2 at the START of the observation,
// |z_start| <= zmax, and |w| <= wmax. Internally every template is parameterised by the
// mid-observation drift z_mid = z_start + w/2; time reversal maps z_mid -> -z_mid with the same
// power profile, so each (z_start, w) is represented by (|z_mid|, w). The bank therefore covers
// the whole user space (both signs of acceleration) with no redundant half.
// (v2 bounded |z_mid| by zmax instead, which did not match the user's definition of zmax.)
static inline int jp_build_template_bank(jp_template_bank_t* bank, int zmax, int zstep, int wmax, int wstep, int nbox) {
    memset(bank, 0, sizeof(*bank));
    int kz = zmax / zstep;
    int kw = (wmax > 0) ? wmax / wstep : 0;
    int nw = 2 * kw + 1;
    // unique (z_mid, w) pairs; w = 0 row first (PULSCAN), then w = -kw..kw (skipping 0)
    int cap_p = nw * (2 * kz + 1);
    double* PZ = (double*)malloc(sizeof(double) * cap_p);
    double* PW = (double*)malloc(sizeof(double) * cap_p);
    double* tmp = (double*)malloc(sizeof(double) * (2 * kz + 1));
    int ntot = 0;
    for (int iw = 0; iw < nw; iw++) {
        int k = (iw == 0) ? 0 : ((iw - 1) < kw ? -kw + (iw - 1) : (iw - kw));
        double w = (double)(k * wstep);
        int n = 0;
        for (int iz = -kz; iz <= kz; iz++) tmp[n++] = fabs(iz * zstep + 0.5 * w);
        qsort(tmp, n, sizeof(double), jp_cmp_double);
        for (int i = 0; i < n; i++) {
            if (i > 0 && tmp[i] == tmp[i - 1]) continue;
            PZ[ntot] = tmp[i]; PW[ntot] = w; ntot++;
        }
    }
    free(tmp);
    jp_template_t* T = (jp_template_t*)malloc(sizeof(jp_template_t) * ntot);
    jp_box_t* B = (jp_box_t*)malloc(sizeof(jp_box_t) * (size_t)ntot * nbox);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int idx = 0; idx < ntot; idx++) jp_build_template(PZ[idx], PW[idx], nbox, &T[idx], B + (size_t)idx * nbox);
    free(PZ); free(PW);
    bank->templates = (jp_template_t*)malloc(sizeof(jp_template_t) * ntot);
    bank->boxes = (jp_box_t*)malloc(sizeof(jp_box_t) * (size_t)ntot * nbox);
    // deduplicate (hash table on kernel hash, collision-checked)
    size_t cap = 1; while (cap < (size_t)ntot * 2) cap <<= 1;
    int* table = (int*)malloc(sizeof(int) * cap);
    for (size_t i = 0; i < cap; i++) table[i] = -1;
    int nt = 0, nb = 0;
    for (int idx = 0; idx < ntot; idx++) {
        jp_template_t* t = &T[idx];
        jp_box_t* bx = B + (size_t)idx * nbox;
        uint64_t h = jp_template_hash(t, bx);
        size_t slot = h & (cap - 1);
        int dup = 0;
        while (table[slot] >= 0) {
            jp_template_t* o = &bank->templates[table[slot]];
            if (o->nbox == t->nbox && memcmp(bank->boxes + o->first_box, bx, sizeof(jp_box_t) * t->nbox) == 0) { dup = 1; break; }
            slot = (slot + 1) & (cap - 1);
        }
        if (dup) continue;
        table[slot] = nt;
        bank->templates[nt] = *t;
        bank->templates[nt].first_box = nb;
        memcpy(bank->boxes + nb, bx, sizeof(jp_box_t) * t->nbox);
        nb += t->nbox; nt++;
    }
    free(table); free(T); free(B);
    bank->ntemplates = nt;
    bank->nboxes_total = nb;
    bank->nremoved = ntot - nt;
    double zfac = (double)zmax / 6.95;
    bank->analytic_factor = (zfac > 1.0 ? zfac : 1.0) * (double)nw;
    jp_bank_finalise(bank);
    return nt;
}

// z at the START of the observation reported for an incoherent candidate of template (z_mid, w):
// the power profile cannot tell z_mid from -z_mid, so of the two start values -w/2 +- z_mid the
// one inside |z_start| <= zmax is reported (the one nearer zero if both are).
static inline double jp_report_z_start(double z_mid, double w, int zmax) {
    double a = z_mid - 0.5 * w, b = -z_mid - 0.5 * w;
    int oka = fabs(a) <= zmax + 1e-6, okb = fabs(b) <= zmax + 1e-6;
    if (oka && !okb) return a;
    if (okb && !oka) return b;
    return (fabs(a) <= fabs(b)) ? a : b;
}

/* Template file format v2 (text, '#' comments):
 *   jerk_pulscan_bank 2
 *   trials <H> <per_bin_all> <per_bin_pul>      (optional, one per calibrated harmonic stage)
 *   <z> <w> <rmid_offset> <is_pulscan> <nbox> [<start> <width> <weight>]*nbox
 */
static inline int jp_write_template_bank(const char* filename, const jp_template_bank_t* bank) {
    FILE* f = fopen(filename, "w");
    if (!f) { fprintf(stderr, "Could not open %s for writing\n", filename); return 1; }
    fprintf(f, "# Jerk PULSCAN template bank\n# z_mid w rmid_offset is_pulscan nbox [start width weight]*nbox\n");
    fprintf(f, "jerk_pulscan_bank 2\n");
    for (int H = 1; H <= JP_MAX_HARM; H++)
        if (bank->have_trials[H]) fprintf(f, "trials %d %.10g %.10g\n", H, bank->trials_all[H], bank->trials_pul[H]);
    for (int i = 0; i < bank->ntemplates; i++) {
        const jp_template_t* t = &bank->templates[i];
        fprintf(f, "%.6f %.6f %.9f %d %d", t->z, t->w, t->rmid_offset, t->is_pulscan, t->nbox);
        for (int b = 0; b < t->nbox; b++) {
            const jp_box_t* bx = &bank->boxes[t->first_box + b];
            fprintf(f, " %d %d %.6f", bx->start, bx->width, bx->weight);
        }
        fprintf(f, "\n");
    }
    fclose(f);
    return 0;
}

static inline int jp_read_template_bank(const char* filename, jp_template_bank_t* bank) {
    memset(bank, 0, sizeof(*bank));
    FILE* f = fopen(filename, "r");
    if (!f) { fprintf(stderr, "Could not open template file %s\n", filename); return 1; }
    char* line = (char*)malloc(JP_MAX_LINE);
    int cap_t = 1024, cap_b = 4096;
    bank->templates = (jp_template_t*)malloc(sizeof(jp_template_t) * cap_t);
    bank->boxes = (jp_box_t*)malloc(sizeof(jp_box_t) * cap_b);
    int v2 = 0;
    while (fgets(line, JP_MAX_LINE, f)) {
        char* p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '#' || *p == '\n' || *p == '\0') continue;
        if (strncmp(p, "jerk_pulscan_bank", 17) == 0) { v2 = 1; continue; }
        if (strncmp(p, "trials_factor", 13) == 0) { bank->analytic_factor = atof(p + 13); bank->trials_mode = 1; continue; }
        if (strncmp(p, "trials ", 7) == 0) {
            int H; double a, b;
            if (sscanf(p + 7, "%d %lf %lf", &H, &a, &b) == 3 && H >= 1 && H <= JP_MAX_HARM) {
                bank->trials_all[H] = a; bank->trials_pul[H] = b; bank->have_trials[H] = 1;
            }
            continue;
        }
        if (bank->ntemplates == cap_t) { cap_t *= 2; bank->templates = (jp_template_t*)realloc(bank->templates, sizeof(jp_template_t) * cap_t); }
        jp_template_t* t = &bank->templates[bank->ntemplates];
        memset(t, 0, sizeof(*t));
        char* end;
        t->z = strtod(p, &end); p = end;
        t->w = strtod(p, &end); p = end;
        t->rmid_offset = strtod(p, &end); p = end;
        if (v2) { t->is_pulscan = (int)strtol(p, &end, 10); p = end; }
        else t->is_pulscan = (t->w == 0.0);
        t->nbox = (int)strtol(p, &end, 10); p = end;
        t->first_box = bank->nboxes_total;
        for (int b = 0; b < t->nbox; b++) {
            if (bank->nboxes_total == cap_b) { cap_b *= 2; bank->boxes = (jp_box_t*)realloc(bank->boxes, sizeof(jp_box_t) * cap_b); }
            jp_box_t* bx = &bank->boxes[bank->nboxes_total++];
            bx->start = (int)strtol(p, &end, 10); p = end;
            bx->width = (int)strtol(p, &end, 10); p = end;
            bx->weight = (float)strtod(p, &end); p = end;
            if (bx->start < 0 || bx->width < 1) {
                fprintf(stderr, "Bad boxcar in template %d of %s\n", bank->ntemplates, filename);
                free(line); fclose(f); return 1;
            }
        }
        bank->ntemplates++;
    }
    free(line);
    fclose(f);
    if (bank->ntemplates == 0) { fprintf(stderr, "No templates found in %s\n", filename); return 1; }
    if (bank->trials_mode == 1 && bank->analytic_factor <= 0.0) bank->analytic_factor = (double)bank->ntemplates;
    jp_bank_finalise(bank);
    return 0;
}

static inline void jp_free_template_bank(jp_template_bank_t* bank) {
    free(bank->templates); free(bank->boxes);
    bank->templates = NULL; bank->boxes = NULL;
}

static inline void jp_print_bank_summary(const jp_template_bank_t* bank) {
    double mean_nbox = (double)bank->nboxes_total / bank->ntemplates;
    double eta = 0.0; int ne = 0;
    for (int i = 0; i < bank->ntemplates; i++) if (!bank->templates[i].is_pulscan && bank->templates[i].eta > 0) { eta += bank->templates[i].eta; ne++; }
    printf("Template bank:              %d templates (%d PULSCAN boxcars, %d duplicates removed), %d boxcars (mean %.2f, max %d), max kernel length %d bins\n",
           bank->ntemplates, bank->npulscan, bank->nremoved, bank->nboxes_total, mean_nbox, bank->max_nbox, bank->max_length);
    if (ne) printf("Mean jerk-template efficiency vs true response: %.3f\n", eta / ne);
}

/* ------------------------------------------------------------------------- */
/*  Input: .inf / .fft, normalisation, decimation                            */
/* ------------------------------------------------------------------------- */

static inline double jp_read_tsamp_from_inf(const char* fftfile) {
    size_t n = strlen(fftfile);
    char* inf = (char*)malloc(n + 5);
    strcpy(inf, fftfile);
    if (n >= 4 && strcmp(inf + n - 4, ".fft") == 0) strcpy(inf + n - 4, ".inf");
    else strcat(inf, ".inf");
    FILE* f = fopen(inf, "r");
    if (!f) {
        printf(RED FLASHING "ERROR" RESET ": Could not open %s file.\n", inf);
        free(inf);
        return 0.0;
    }
    char line[1024];
    double tsamp = 0.0;
    while (fgets(line, sizeof(line), f)) {
        if (strstr(line, "Width of each time series bin (sec)")) {
            char* eq = strchr(line, '=');
            if (eq) tsamp = atof(eq + 1);
            break;
        }
    }
    fclose(f);
    free(inf);
    return tsamp;
}

static inline float* jp_read_fft(const char* filepath, long* num_complex) {
    FILE* f = fopen(filepath, "rb");
    if (!f) { perror("Error opening file"); return NULL; }
    fseek(f, 0, SEEK_END);
    long filesize = ftell(f);
    fseek(f, 0, SEEK_SET);
    size_t num_floats = filesize / sizeof(float);
    float* data = (float*)malloc(sizeof(float) * (num_floats ? num_floats : 1));
    size_t n = fread(data, sizeof(float), num_floats, f);
    fclose(f);
    if (n % 2 != 0 || n == 0) {
        fprintf(stderr, "Data file is empty or does not contain an even number of floats\n");
        free(data);
        return NULL;
    }
    *num_complex = (long)(n / 2);
    return data;
}

#define JP_ELEM_SWAP(a,b) { float t_=(a);(a)=(b);(b)=t_; }
static inline float jp_median(float arr[], long n) {
    long low = 0, high = n - 1, median = (low + high) / 2, middle, ll, hh;
    for (;;) {
        if (high <= low) return arr[median];
        if (high == low + 1) {
            if (arr[low] > arr[high]) JP_ELEM_SWAP(arr[low], arr[high]);
            return arr[median];
        }
        middle = (low + high) / 2;
        if (arr[middle] > arr[high]) JP_ELEM_SWAP(arr[middle], arr[high]);
        if (arr[low] > arr[high])    JP_ELEM_SWAP(arr[low], arr[high]);
        if (arr[middle] > arr[low])  JP_ELEM_SWAP(arr[middle], arr[low]);
        JP_ELEM_SWAP(arr[middle], arr[low + 1]);
        ll = low + 1;
        hh = high;
        for (;;) {
            do ll++; while (arr[low] > arr[ll]);
            do hh--; while (arr[hh] > arr[low]);
            if (hh < ll) break;
            JP_ELEM_SWAP(arr[ll], arr[hh]);
        }
        JP_ELEM_SWAP(arr[low], arr[hh]);
        if (hh <= median) low = ll;
        if (hh >= median) high = hh - 1;
    }
}
#undef JP_ELEM_SWAP

static inline void jp_normalize_chunk(float* chunk, long n, float* scratch) {
    if (n == 0) return;
    memcpy(scratch, chunk, sizeof(float) * n);
    float median = jp_median(scratch, n);
    for (long i = 0; i < n; i++) scratch[i] = fabsf(scratch[i] - median);
    float mad = jp_median(scratch, n);
    mad *= 1.4826f;
    if (mad != 0.0f)
        for (long i = 0; i < n; i++) chunk[i] = (chunk[i] - median) / mad;
}

static inline float* jp_normalised_powers(const float* data, long N, long chunk_size) {
    float* P = (float*)malloc(sizeof(float) * N);
    long nchunks = (N + chunk_size - 1) / chunk_size;
    #pragma omp parallel for schedule(dynamic)
    for (long c = 0; c < nchunks; c++) {
        long s = c * chunk_size;
        long e = (s + chunk_size < N) ? s + chunk_size : N;
        long n = e - s;
        float* re = (float*)malloc(sizeof(float) * n);
        float* im = (float*)malloc(sizeof(float) * n);
        float* scratch = (float*)malloc(sizeof(float) * n);
        for (long i = 0; i < n; i++) { re[i] = data[2 * (s + i)]; im[i] = data[2 * (s + i) + 1]; }
        jp_normalize_chunk(re, n, scratch);
        jp_normalize_chunk(im, n, scratch);
        for (long i = 0; i < n; i++) P[s + i] = re[i] * re[i] + im[i] * im[i];
        free(re); free(im); free(scratch);
    }
    P[0] = 0.0f;
    return P;
}

// X_j = sum_{h=1..H} sum_{k=0..h-1} P[h*j + k],  j < N/H
static inline float* jp_harmonic_sum(const float* P, long N, int H, long* N_h) {
    long n = N / H;
    float* X = (float*)malloc(sizeof(float) * (n > 0 ? n : 1));
    #pragma omp parallel for
    for (long j = 0; j < n; j++) {
        float acc = 0.0f;
        for (int h = 1; h <= H; h++) {
            float part = 0.0f;
            for (int k = 0; k < h; k++) part += P[(long)h * j + k];
            acc += part;
        }
        X[j] = acc;
    }
    *N_h = n;
    return X;
}


// Host emulation of the GPU median-of-medians normalisation (4096-bin blocks, groups of 4,
// mean of the middle two, MAD scale corrected to 1.4210). Used to calibrate the GPU default path.
#define JP_MOM_MAD_SCALE 1.4210f
static inline void jp_mom_block(float* x) {
    float a[4096], m[4096];
    memcpy(a, x, sizeof(a));
    for (int up = 1024; up > 0; up >>= 2)
        for (int l = 0; l < up; l++) {
            float v0 = a[l], v1 = a[l + up], v2 = a[l + 2 * up], v3 = a[l + 3 * up];
            float mn = fminf(fminf(fminf(v0, v1), v2), v3), mx = fmaxf(fmaxf(fmaxf(v0, v1), v2), v3);
            a[l] = (v0 + v1 + v2 + v3 - mn - mx) * 0.5f;
        }
    float med = a[0];
    for (int i = 0; i < 4096; i++) m[i] = fabsf(x[i] - med);
    for (int up = 1024; up > 0; up >>= 2)
        for (int l = 0; l < up; l++) {
            float v0 = m[l], v1 = m[l + up], v2 = m[l + 2 * up], v3 = m[l + 3 * up];
            float mn = fminf(fminf(fminf(v0, v1), v2), v3), mx = fmaxf(fmaxf(fmaxf(v0, v1), v2), v3);
            m[l] = (v0 + v1 + v2 + v3 - mn - mx) * 0.5f;
        }
    float mad = m[0] * JP_MOM_MAD_SCALE;
    for (int i = 0; i < 4096; i++) x[i] = (x[i] - med) / mad;
}

static inline float* jp_mom_normalised_powers(const float* data, long N) {
    float* P = (float*)malloc(sizeof(float) * N);
    #pragma omp parallel for
    for (long b = 0; b < N / 4096; b++) {
        float re[4096], im[4096];
        for (int i = 0; i < 4096; i++) { re[i] = data[2 * (b * 4096 + i)]; im[i] = data[2 * (b * 4096 + i) + 1]; }
        jp_mom_block(re); jp_mom_block(im);
        for (int i = 0; i < 4096; i++) P[b * 4096 + i] = re[i] * re[i] + im[i] * im[i];
    }
    P[0] = 0.0f;
    return P;
}

/* ------------------------------------------------------------------------- */
/*  Trials calibration on simulated noise                                    */
/* ------------------------------------------------------------------------- */
//
// We generate JP_CAL_BINS bins of complex white Gaussian noise, normalise them with the
// same method as the data (median/MAD per chunk, or the GPU median-of-medians: the scale
// estimate's own noise widens the tail of wide kernels and must be included), apply the
// same harmonic decimation, run the real search
// (callback) and take, per chunk, the smallest single-trial p over (a) all templates and
// (b) the PULSCAN templates. Under H0 that minimum is Beta(1, N_chunk); the MLE
// N_chunk / chunkwidth is the number of independent trials per bin.
//
// Correlated searches have a per-bin trial count that grows slowly towards the far tail.
// We therefore also take minima over groups of 1, 2, 4, ... chunks (smaller p) and use the
// largest per-bin count found (conservative), times a safety factor JP_CAL_SAFETY.

#define JP_CAL_BINS (1L << 23)
#define JP_CAL_CHUNK 32768
#define JP_CAL_SAFETY 1.5

// search callback: fill best_y[t * nchunks + c] with max over chunk c of template t's output
typedef void (*jp_search_fn)(const float* X, long N_h, int H, int chunkwidth, long nchunks, double* best_y, void* ctx);

static inline uint64_t jp_splitmix(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline double jp_mle_trials_per_bin(const double* minlogp, long n, int group, long chunkwidth) {
    // minima over groups of `group` consecutive chunks
    long ng = n / group;
    if (ng < 4) return -1.0;
    double acc = 0.0;
    for (long g = 0; g < ng; g++) {
        double m = 0.0;
        for (int i = 0; i < group; i++) if (minlogp[g * group + i] < m) m = minlogp[g * group + i];
        acc += log1p(-exp(m));
    }
    double Ng = -(double)ng / acc;
    return Ng / ((double)group * chunkwidth);
}

// Normalised noise powers for calibration realisation `real` (deterministic)
static inline float* jp_cal_noise_powers(long N, long norm_chunk, int real) {
    float* raw = (float*)malloc(sizeof(float) * 2 * N);
    #pragma omp parallel for
    for (long blk = 0; blk < N / 4096; blk++) {
        uint64_t s = 0x5EED0000ULL + (uint64_t)blk * 7919ULL + (uint64_t)real * 0x9E3779B97F4A7C15ULL;
        for (long i = blk * 4096; i < (blk + 1) * 4096; i++) {
            double u1 = ((jp_splitmix(&s) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            double u2 = ((jp_splitmix(&s) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            double r = sqrt(-2.0 * log(u1));
            raw[2 * i] = (float)(r * cos(2.0 * M_PI * u2));
            raw[2 * i + 1] = (float)(r * sin(2.0 * M_PI * u2));
        }
    }
    float* P = (norm_chunk > 0) ? jp_normalised_powers(raw, N, norm_chunk) : jp_mom_normalised_powers(raw, N);
    free(raw);
    return P;
}

static inline void jp_calibrate_trials(jp_template_bank_t* bank, int numharm, jp_search_fn search, void* ctx, int verbose, long norm_chunk) {
    long N = JP_CAL_BINS;
    float* P0 = jp_cal_noise_powers(N, norm_chunk, 0);
    for (int H = 1; H <= numharm; H++) {
        if (bank->have_trials[H]) continue;
        // stage H searches N/H bins: use H independent realisations so every stage has
        // ~JP_CAL_BINS / JP_CAL_CHUNK chunk minima (v2 used one, which left high H noisy)
        long nch_per = (N / H) / JP_CAL_CHUNK;
        long nchunks_tot = nch_per * H;
        double* minall = (double*)malloc(sizeof(double) * nchunks_tot);
        double* minpul = (double*)malloc(sizeof(double) * nchunks_tot);
        for (int real = 0; real < H; real++) {
            float* P = (real == 0) ? P0 : jp_cal_noise_powers(N, norm_chunk, real);
            long N_h;
            float* Xs = jp_harmonic_sum(P, N, H, &N_h);
            if (real > 0) free(P);
            float* X = (float*)calloc(N_h + bank->max_length + 1, sizeof(float));
            memcpy(X, Xs, sizeof(float) * N_h); free(Xs);
            double* best = (double*)malloc(sizeof(double) * (size_t)bank->ntemplates * nch_per);
            search(X, nch_per * JP_CAL_CHUNK, H, JP_CAL_CHUNK, nch_per, best, ctx);
            #pragma omp parallel for schedule(dynamic)
            for (long c = 0; c < nch_per; c++) {
                double ma = 0.0, mp = 0.0;
                for (int t = 0; t < bank->ntemplates; t++) {
                    double lp = jp_template_logp(best[(size_t)t * nch_per + c], &bank->templates[t], H);
                    if (lp < ma) ma = lp;
                    if (bank->templates[t].is_pulscan && lp < mp) mp = lp;
                }
                minall[real * nch_per + c] = ma; minpul[real * nch_per + c] = mp;
            }
            free(best); free(X);
        }
        double ta = 0.0, tp = 0.0;
        for (int g = 1; g <= 16; g <<= 1) {
            double a = jp_mle_trials_per_bin(minall, nchunks_tot, g, JP_CAL_CHUNK);
            double p = jp_mle_trials_per_bin(minpul, nchunks_tot, g, JP_CAL_CHUNK);
            if (verbose) printf("  calibration H=%d, groups of %2d chunks: trials/bin all %.2f, PULSCAN-only %.2f\n", H, g, a, p);
            if (a > ta) ta = a;
            if (p > tp) tp = p;
        }
        bank->trials_all[H] = ta * JP_CAL_SAFETY;
        bank->trials_pul[H] = (bank->npulscan ? tp : ta) * JP_CAL_SAFETY;
        bank->have_trials[H] = 1;
        free(minall); free(minpul);
    }
    free(P0);
}

// Cache file: one line per (bank hash, H):  <hash> <H> <all> <pul>
static inline void jp_cache_path(char* out, size_t n) {
    const char* env = getenv("JERK_PULSCAN_CACHE");
    if (env && *env) { snprintf(out, n, "%s", env); return; }
    const char* home = getenv("HOME");
    char dir[2048];
    snprintf(dir, sizeof(dir), "%s/.cache", home ? home : ".");
    mkdir(dir, 0755);
    snprintf(dir, sizeof(dir), "%s/.cache/jerk_pulscan", home ? home : ".");
    mkdir(dir, 0755);
    snprintf(out, n, "%s/trials_v3.txt", dir);
}

static inline uint64_t jp_cache_key(const jp_template_bank_t* bank, long norm_chunk) {
    return jp_fnv1a(bank->hash, &norm_chunk, sizeof(norm_chunk));
}

static inline void jp_cache_load(jp_template_bank_t* bank, int numharm, long norm_chunk) {
    uint64_t key = jp_cache_key(bank, norm_chunk);
    char path[4096]; jp_cache_path(path, sizeof(path));
    FILE* f = fopen(path, "r");
    if (!f) return;
    unsigned long long h; int H; double a, p;
    while (fscanf(f, "%llx %d %lf %lf", &h, &H, &a, &p) == 4)
        if ((uint64_t)h == key && H >= 1 && H <= numharm && !bank->have_trials[H]) {
            bank->trials_all[H] = a; bank->trials_pul[H] = p; bank->have_trials[H] = 1;
        }
    fclose(f);
}

static inline void jp_cache_store(const jp_template_bank_t* bank, int numharm, long norm_chunk) {
    char path[4096]; jp_cache_path(path, sizeof(path));
    FILE* f = fopen(path, "a");
    if (!f) return;
    for (int H = 1; H <= numharm; H++)
        if (bank->have_trials[H]) fprintf(f, "%016llx %d %.10g %.10g\n", (unsigned long long)jp_cache_key(bank, norm_chunk), H, bank->trials_all[H], bank->trials_pul[H]);
    fclose(f);
}

// Make sure trials are known for H = 1..numharm (template file, cache, or calibrate now)
// norm_chunk > 0: CPU median/MAD normalisation with that chunk size; 0: GPU median-of-medians
static inline void jp_ensure_trials(jp_template_bank_t* bank, int numharm, jp_search_fn search, void* ctx, int recalibrate, long norm_chunk) {
    if (bank->trials_mode == 1) return;
    if (recalibrate) for (int H = 1; H <= numharm; H++) bank->have_trials[H] = 0;
    else jp_cache_load(bank, numharm, norm_chunk);
    int missing = 0;
    for (int H = 1; H <= numharm; H++) if (!bank->have_trials[H]) missing = 1;
    if (!missing) return;
    printf("Calibrating the number of independent trials on simulated noise (one-off, cached)...\n");
    jp_calibrate_trials(bank, numharm, search, ctx, 1, norm_chunk);
    jp_cache_store(bank, numharm, norm_chunk);
}

static inline void jp_print_trials(const jp_template_bank_t* bank, int numharm) {
    if (bank->trials_mode == 1) { printf("Trials per bin (PULSCAN analytic, v1): %.1f\n", bank->analytic_factor); return; }
    for (int H = 1; H <= numharm; H++)
        printf("Trials per bin, harmonic %2d: all templates %.2f, PULSCAN templates %.2f%s\n", H,
               bank->trials_all[H], bank->trials_pul[H],
               (bank->npulscan > 0 && bank->npulscan < bank->ntemplates) ? " (x2 for two looks)" : "");
}

/* ------------------------------------------------------------------------- */
/*  Output                                                                   */
/* ------------------------------------------------------------------------- */

static inline int jp_compare_candidates_sigma(const void* a, const void* b) {
    const jp_candidate_t* A = (const jp_candidate_t*)a;
    const jp_candidate_t* B = (const jp_candidate_t*)b;
    if (A->sigma > B->sigma) return -1;
    if (A->sigma < B->sigma) return 1;
    if (A->r < B->r) return -1;
    if (A->r > B->r) return 1;
    if (A->template_id < B->template_id) return -1;
    if (A->template_id > B->template_id) return 1;
    return A->harmonic - B->harmonic;
}

static inline void jp_output_filename(char* out, size_t outlen, const char* fftfile, const char* tag,
                                      int zmax, int wmax, int numharm, int nbox) {
    size_t n = strlen(fftfile);
    if (n >= 4 && strcmp(fftfile + n - 4, ".fft") == 0) n -= 4;
    snprintf(out, outlen, "%.*s_JERK_ZMAX_%d_WMAX_%d_NUMHARM_%d_NBOX_%d_%s.jpulscand",
             (int)n, fftfile, zmax, wmax, numharm, nbox, tag);
}

static inline int jp_write_candidates(const char* filename, jp_candidate_t* cands, long n, double T) {
    qsort(cands, n, sizeof(jp_candidate_t), jp_compare_candidates_sigma);
    FILE* f = fopen(filename, "w");
    if (!f) { fprintf(stderr, "Could not open %s for writing\n", filename); return 1; }
    fprintf(f, "%10s %12s %12s %14s %12s %14s %10s %16s %10s %14s %14s %8s %8s\n",
            "sigma", "power", "period_ms", "frequency_hz", "rbin", "f-dot", "z",
            "f-ddot", "w", "acceleration", "jerk", "harmonic", "template");
    for (long i = 0; i < n; i++) {
        jp_candidate_t* c = &cands[i];
        double freq = c->r / T;
        double fdot = c->z / (T * T);
        double fddot = c->w / (T * T * T);
        double period_ms = (freq != 0.0) ? 1000.0 / freq : 0.0;
        double accel = (freq != 0.0) ? fdot * JP_SPEED_OF_LIGHT / freq : 0.0;
        double jerk = (freq != 0.0) ? fddot * JP_SPEED_OF_LIGHT / freq : 0.0;
        fprintf(f, "%10.4f %12.4f %12.6f %14.6f %12.2f %14.8e %10.1f %16.8e %10.1f %14.6f %14.6e %8d %8d\n",
                c->sigma, c->power, period_ms, freq, c->r, fdot, c->z, fddot, c->w,
                accel, jerk, c->harmonic, c->template_id);
    }
    fclose(f);
    return 0;
}

/* ------------------------------------------------------------------------- */
/*  Argument checks shared by both front ends                                 */
/* ------------------------------------------------------------------------- */

static inline int jp_check_args(int zmax, int zstep, int wmax, int wstep, int nbox, int numharm, int chunkwidth) {
    if (zmax < 0)  { printf("ERROR: -zmax must be >= 0\n"); return 1; }
    if (wmax < 0)  { printf("ERROR: -wmax must be >= 0\n"); return 1; }
    if (zstep < 1) { printf("ERROR: -zstep must be >= 1\n"); return 1; }
    if (wstep < 1) { printf("ERROR: -wstep must be >= 1\n"); return 1; }
    if (nbox < 1 || nbox > JP_MAX_WEIGHTS) { printf("ERROR: -nbox must be between 1 and %d\n", JP_MAX_WEIGHTS); return 1; }
    if (numharm < 1 || numharm > JP_MAX_HARM) { printf("ERROR: -numharm must be between 1 and %d\n", JP_MAX_HARM); return 1; }
    if (chunkwidth < 1) { printf("ERROR: -chunkwidth must be >= 1\n"); return 1; }
    return 0;
}

static inline int jp_check_unknown_args(int argc, char* argv[], const char* const* known) {
    for (int i = 2; i < argc; i++) {
        if (argv[i][0] != '-') continue;
        int ok = 0;
        for (int k = 0; known[k]; k++) if (strcmp(argv[i], known[k]) == 0) { ok = 1; break; }
        if (!ok) {
            // allow negative numbers as values
            char* end; strtod(argv[i], &end);
            if (*end == '\0') continue;
            printf("ERROR: unknown option %s\n", argv[i]);
            return 1;
        }
    }
    return 0;
}

static const char* jerk_pulscan_frame __attribute__((unused)) =
"    .          .     .     *        .   .   .     .\n"
"         " BOLD "___________      . __" RESET " .  .   *  .   .  .  .     .\n"
"    . *   " BOLD "_____  __ \\__+ __/ /_____________ _____" RESET " .    " FLASHING "*" RESET "  .\n"
"  +    .   " BOLD "___  /_/ / / / / / ___/ ___/ __ `/ __ \\" RESET "     + .\n"
" .          " BOLD "_  ____/ /_/ / (__  ) /__/ /_/ / / / /" RESET " .  *     . \n"
"       .    " BOLD "/_/ *  \\__,_/_/____/\\___/\\__,_/_/ /_/" RESET "    \n"
"    *    +     .     .     . +     .     +   .      *   +\n"
"                 " BOLD "J E R K" RESET "   v" JP_VERSION "   (recursive boxcar)\n"
"  Based on PULSCAN: J. White, K. Adamek, J. Roy, S. Ransom, W. Armour 2023\n\n";

#endif // JERK_COMMON_H
