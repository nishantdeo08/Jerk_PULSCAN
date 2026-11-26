// Jerk PULSCAN - shared host code (C99, also compiles as C++ for nvcc)
//
// Used by both jerk_pulscan.c (CPU/OpenMP) and jerk_pulscan_gpu.cu (CUDA).
// Contains:
//   * jerk template generation ("recursive boxcar" kernels built from n boxcars)
//   * template file read/write (so Python/CPU/GPU can share identical templates)
//   * candidate statistics (chi^2 -> sigma, as in PULSCAN, generalised to
//     weighted boxcar sums)
//   * .fft/.inf reading, PULSCAN-style median/MAD normalisation, harmonic decimation
//   * candidate output
//
// Based on PULSCAN by J. White, K. Adamek, J. Roy, S. Ransom, W. Armour (2023)

#ifndef JERK_COMMON_H
#define JERK_COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define JP_SPEED_OF_LIGHT 299792458.0
#define JP_MAX_LINE 65536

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

// One boxcar of a recursive-boxcar kernel.
// Kernel bin d (0 <= d < template.length) gets +weight if start <= d < start+width.
typedef struct {
    int   start;
    int   width;
    float weight;
} jp_box_t;

// One jerk template = a sum of nbox boxcars.
typedef struct {
    double z;            // fdot * T^2   (bins drifted over the observation)
    double w;            // fddot * T^3
    int    length;       // kernel length in bins
    int    nbox;         // number of boxcars after merging identical ones
    int    first_box;    // index into the global box array
    double s1;           // sum_d K(d)
    double s2;           // sum_d K(d)^2
    double rmid_offset;  // r(T/2) relative to kernel bin 0
} jp_template_t;

typedef struct {
    jp_template_t* templates;
    jp_box_t*      boxes;
    int            ntemplates;
    int            nboxes_total;
    int            max_length;     // longest kernel (halo needed by the search)
    int            max_nbox;
    double         trials_factor;  // independent trials per spectral bin
} jp_template_bank_t;

typedef struct {
    double sigma;
    double power;      // chi^2-equivalent power y/c, y = sum_d K(d) X[i+d], c = S2/S1
    double r;          // Fourier bin at mid-observation (fundamental)
    long   index;      // window start bin in the (decimated) search array
    double z;
    double w;
    int    harmonic;
    int    template_id;
} jp_candidate_t;

/* ------------------------------------------------------------------------- */
/*  Statistics (ported from PULSCAN / PRESTO)                                */
/* ------------------------------------------------------------------------- */

// log Q(a, x), Q = upper regularised incomplete gamma, evaluated in log space
// (series / Lentz continued fraction, Numerical Recipes 6.2).
// PULSCAN's asymptotic expansion is only exact for integer a; the recursive
// boxcar statistic has non-integer effective dof, so this general form is used.
// For integer a it agrees with PULSCAN to rounding.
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

static inline double jp_extended_equiv_gaussian_sigma(double logp) {
    double t, num, denom;
    t = sqrt(-2.0 * logp);
    num = 2.515517 + t * (0.802853 + t * 0.010328);
    denom = 1.0 + t * (1.432788 + t * (0.189269 + t * 0.001308));
    return t - num / denom;
}

// Natural log of the chi^2 survival probability, valid for non-integer dof
static inline double jp_chi2_logp(double chi2, double dof) {
    if (chi2 <= 0.0) return 0.0;
    return jp_log_gammaq(0.5 * dof, 0.5 * chi2);
}

// x such that the upper Gaussian tail Q(x) = q, for 0 < q < 1.
// Acklam's rational approximation + one Halley refinement step (~1e-15 rel.).
// Thread-safe replacement for cdfnor() (the cdflib routines keep static state).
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
    // x below is the lower-tail quantile of p; the answer is -x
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
    // Halley step on Phi(x) = p
    double e = 0.5 * erfc(-x / sqrt(2.0)) - p;
    double u = e * sqrt(2.0 * M_PI) * exp(0.5 * x * x);
    x = x - u / (1.0 + 0.5 * x * u);
    return -x;
}

static inline double jp_equivalent_gaussian_sigma(double logp) {
    double x;
    if (logp >= 0.0) return 0.0;             // guard: probability >= 1 after trials correction
    if (logp < -600.0) x = jp_extended_equiv_gaussian_sigma(logp);
    else               x = jp_inverse_normal_upper(exp(logp));
    return (x < 0.0) ? 0.0 : x;
}

// Significance of a weighted boxcar sum.
//
// y = sum_d K(d) X_d where each X_d is the sum of D = h(h+1)/2 normalised powers
// (chi^2 with 2 dof each). y is approximated as c * chi^2_nu (Welch-Satterthwaite):
//     c  = S2 / S1,   nu = 2 D S1^2 / S2,   S1 = sum K, S2 = sum K^2
// For a single unit-weight boxcar of width W this reduces exactly to PULSCAN:
//     c = 1, nu = 2 D W.
static inline double jp_candidate_sigma(double y, const jp_template_t* t, int harmonic, double num_trials) {
    if (y <= 0.0) return 0.0;
    double D = 0.5 * harmonic * (harmonic + 1);
    double c = t->s2 / t->s1;
    double nu = 2.0 * D * t->s1 * t->s1 / t->s2;
    double logp = jp_chi2_logp(y / c, nu) + log(num_trials);
    return jp_equivalent_gaussian_sigma(logp);
}

// Smallest y with sigma >= sigma_threshold (bisection). Used to screen per-chunk
// maxima cheaply before computing the exact sigma.
static inline double jp_power_threshold(const jp_template_t* t, int harmonic, double num_trials, double sigma_threshold) {
    double D = 0.5 * harmonic * (harmonic + 1);
    double lo = 0.0;
    double hi = 2.0 * D * t->s1;          // the mean of y
    if (hi <= 0.0) hi = 1.0;
    int guard = 0;
    while (jp_candidate_sigma(hi, t, harmonic, num_trials) < sigma_threshold && guard < 200) {
        lo = hi;
        hi *= 1.5;
        guard++;
    }
    for (int it = 0; it < 60; it++) {
        double mid = 0.5 * (lo + hi);
        if (jp_candidate_sigma(mid, t, harmonic, num_trials) < sigma_threshold) lo = mid;
        else hi = mid;
    }
    return lo;  // conservative (slightly low): exact sigma is recomputed for survivors
}

/* ------------------------------------------------------------------------- */
/*  Jerk template generation                                                 */
/* ------------------------------------------------------------------------- */
//
// A signal with Fourier-frequency drift r(u) = z u + (w/2) u^2  (u = t/T in [0,1])
// deposits power in bin r in proportion to the time it spends there
// (~ 1/|dr/du|).  For w = 0 that profile is flat -> PULSCAN's boxcar.
// For w != 0 the profile is monotone (with a pile-up at the turning point if
// there is one), so it is approximated by a "layer cake" of n nested boxcars:
//
//      level k (k = 1..n) = boxcar covering every bin whose dwell time is
//                           > (k-1)/n of the peak dwell time
//
// and the kernel is K = sum_k boxcar_k.  Identical levels are merged (weight
// summed).
//
// Sub-bin offset: the signal's starting frequency lies at an unknown fraction
// delta in [0,1) of a bin, so the dwell in kernel bin b is the time spent in
// x = r - rmin in [b - delta, b + 1 - delta).  We take the envelope (max over
// delta) of that, which makes w = 0 exactly PULSCAN's flat boxcar of z+1 bins.
//
// Implementation: sample u at M midpoints, histogram x on a fine grid of
// JP_FINE sub-bins per bin, then slide a unit-width window.  All counts are
// integers, and the same operation order is used in the Python version, so the
// templates are identical.
#define JP_FINE 32

static inline int jp_build_template(double z, double w, int nbox, jp_template_t* t, jp_box_t* boxes_out) {
    double rmin = 0.0, rmax = z + 0.5 * w;
    if (rmax < rmin) { double tmp = rmin; rmin = rmax; rmax = tmp; }
    if (w != 0.0) {
        double us = -z / w;
        if (us > 0.0 && us < 1.0) {
            double rs = z * us + 0.5 * w * us * us;
            if (rs < rmin) rmin = rs;
            if (rs > rmax) rmax = rs;
        }
    }
    double span = rmax - rmin;
    const int F = JP_FINE;
    long nf = (long)floor(span * F) + 1;          // fine bins covering [0, span]
    long M = 8 * nf;
    if (M < 4096) M = 4096;

    // fine histogram -> prefix counts
    long* CF = (long*)calloc(nf + 1, sizeof(long));
    for (long m = 0; m < M; m++) {
        double u = ((double)m + 0.5) / (double)M;
        double r = z * u + 0.5 * w * u * u;
        long f = (long)floor((r - rmin) * F);
        if (f < 0) f = 0;
        if (f > nf - 1) f = nf - 1;
        CF[f + 1] += 1;
    }
    for (long f = 0; f < nf; f++) CF[f + 1] += CF[f];

    // envelope over sub-bin offsets
    int L = (int)floor(span) + 2;
    long* env = (long*)calloc(L, sizeof(long));
    for (int b = 0; b < L; b++) {
        long best = 0;
        for (int j = 0; j < F; j++) {
            long s = (long)b * F - j, e = s + F;
            if (s < 0) s = 0;
            if (e > nf) e = nf;
            if (e <= s) continue;
            long cnt = CF[e] - CF[s];
            if (cnt > best) best = cnt;
        }
        env[b] = best;
    }

    int first = 0, last = L - 1;
    while (first < L - 1 && env[first] == 0) first++;
    while (last > first && env[last] == 0) last--;
    int length = last - first + 1;

    long hmax = 0;
    for (int d = first; d <= last; d++) if (env[d] > hmax) hmax = env[d];

    int* q = (int*)malloc(sizeof(int) * length);
    for (int d = 0; d < length; d++) {
        int qq = (int)ceil((double)nbox * (double)env[first + d] / (double)hmax - 1e-9);
        if (qq < 0) qq = 0;
        if (qq > nbox) qq = nbox;
        q[d] = qq;
    }

    // layer-cake decomposition: one boxcar per level (convex hull of the level set)
    int nb = 0;
    for (int k = 1; k <= nbox; k++) {
        int s = -1, e = -1;
        for (int d = 0; d < length; d++) {
            if (q[d] >= k) { if (s < 0) s = d; e = d; }
        }
        if (s < 0) break;  // levels are nested: nothing above this one either
        if (nb > 0 && boxes_out[nb - 1].start == s && boxes_out[nb - 1].width == e - s + 1) {
            boxes_out[nb - 1].weight += 1.0f;
        } else {
            boxes_out[nb].start = s;
            boxes_out[nb].width = e - s + 1;
            boxes_out[nb].weight = 1.0f;
            nb++;
        }
    }

    t->z = z;
    t->w = w;
    t->length = length;
    t->nbox = nb;
    // r at mid-observation relative to kernel bin 0 (delta taken as 0.5)
    t->rmid_offset = (z * 0.5 + 0.5 * w * 0.25) - rmin + 0.5 - (double)first;

    free(q);
    free(env);
    free(CF);
    return nb;
}

// S1 = sum K, S2 = sum K^2 and length from the boxes
static inline void jp_template_moments(jp_template_t* t, const jp_box_t* boxes) {
    int L = 0;
    for (int b = 0; b < t->nbox; b++) {
        int e = boxes[b].start + boxes[b].width;
        if (e > L) L = e;
    }
    double* K = (double*)calloc(L > 0 ? L : 1, sizeof(double));
    for (int b = 0; b < t->nbox; b++)
        for (int d = boxes[b].start; d < boxes[b].start + boxes[b].width; d++)
            K[d] += boxes[b].weight;
    double s1 = 0.0, s2 = 0.0;
    for (int d = 0; d < L; d++) { s1 += K[d]; s2 += K[d] * K[d]; }
    t->s1 = s1;
    t->s2 = s2;
    if (L > t->length) t->length = L;
    free(K);
}

static inline void jp_bank_finalise(jp_template_bank_t* bank) {
    bank->max_length = 1;
    bank->max_nbox = 1;
    for (int i = 0; i < bank->ntemplates; i++) {
        jp_template_t* t = &bank->templates[i];
        jp_template_moments(t, bank->boxes + t->first_box);
        if (t->length > bank->max_length) bank->max_length = t->length;
        if (t->nbox > bank->max_nbox) bank->max_nbox = t->nbox;
    }
}

// Build the (z, w) grid:  z = 0, zstep, ... <= zmax ;  w = -wmax, -wmax+wstep, ... <= wmax
static inline int jp_build_template_bank(jp_template_bank_t* bank, int zmax, int zstep, int wmax, int wstep, int nbox) {
    if (zstep < 1) zstep = 1;
    if (wstep < 1) wstep = 1;
    if (nbox < 1) nbox = 1;
    int nz = zmax / zstep + 1;
    int nw = (wmax > 0) ? (2 * wmax) / wstep + 1 : 1;

    bank->ntemplates = nz * nw;
    bank->templates = (jp_template_t*)malloc(sizeof(jp_template_t) * bank->ntemplates);
    bank->boxes = (jp_box_t*)malloc(sizeof(jp_box_t) * (size_t)bank->ntemplates * nbox);

    int tcount = 0, bcount = 0;
    for (int iz = 0; iz < nz; iz++) {
        for (int iw = 0; iw < nw; iw++) {
            double z = (double)(iz * zstep);
            double w = (wmax > 0) ? (double)(-wmax + iw * wstep) : 0.0;
            jp_template_t* t = &bank->templates[tcount];
            t->first_box = bcount;
            bcount += jp_build_template(z, w, nbox, t, bank->boxes + bcount);
            tcount++;
        }
    }
    bank->nboxes_total = bcount;
    // independent-trials estimate (v1): PULSCAN's zmax/6.95 (Anderson & Ransom 2018)
    // times the number of distinct w values searched.
    double zfac = (double)zmax / 6.95;
    bank->trials_factor = (zfac > 1.0 ? zfac : 1.0) * (double)nw;
    jp_bank_finalise(bank);
    return bank->ntemplates;
}

/* Template file format (text, whitespace separated, '#' comments):
 *   trials_factor <value>
 *   <z> <w> <rmid_offset> <nbox> <start> <width> <weight> [<start> <width> <weight> ...]
 * One template per line. */
static inline int jp_write_template_bank(const char* filename, const jp_template_bank_t* bank) {
    FILE* f = fopen(filename, "w");
    if (!f) { fprintf(stderr, "Could not open %s for writing\n", filename); return 1; }
    fprintf(f, "# Jerk PULSCAN template bank v1\n");
    fprintf(f, "# z w rmid_offset nbox [start width weight]*nbox\n");
    fprintf(f, "trials_factor %.10g\n", bank->trials_factor);
    for (int i = 0; i < bank->ntemplates; i++) {
        const jp_template_t* t = &bank->templates[i];
        fprintf(f, "%.6f %.6f %.9f %d", t->z, t->w, t->rmid_offset, t->nbox);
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
    FILE* f = fopen(filename, "r");
    if (!f) { fprintf(stderr, "Could not open template file %s\n", filename); return 1; }
    char* line = (char*)malloc(JP_MAX_LINE);
    int cap_t = 1024, cap_b = 4096;
    bank->templates = (jp_template_t*)malloc(sizeof(jp_template_t) * cap_t);
    bank->boxes = (jp_box_t*)malloc(sizeof(jp_box_t) * cap_b);
    bank->ntemplates = 0;
    bank->nboxes_total = 0;
    bank->trials_factor = -1.0;
    while (fgets(line, JP_MAX_LINE, f)) {
        char* p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '#' || *p == '\n' || *p == '\0') continue;
        if (strncmp(p, "trials_factor", 13) == 0) { bank->trials_factor = atof(p + 13); continue; }
        if (bank->ntemplates == cap_t) { cap_t *= 2; bank->templates = (jp_template_t*)realloc(bank->templates, sizeof(jp_template_t) * cap_t); }
        jp_template_t* t = &bank->templates[bank->ntemplates];
        char* end;
        t->z = strtod(p, &end); p = end;
        t->w = strtod(p, &end); p = end;
        t->rmid_offset = strtod(p, &end); p = end;
        t->nbox = (int)strtol(p, &end, 10); p = end;
        t->first_box = bank->nboxes_total;
        t->length = 0;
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
    if (bank->trials_factor <= 0.0) bank->trials_factor = (double)bank->ntemplates;
    jp_bank_finalise(bank);
    return 0;
}

static inline void jp_free_template_bank(jp_template_bank_t* bank) {
    free(bank->templates);
    free(bank->boxes);
    bank->templates = NULL;
    bank->boxes = NULL;
}

static inline void jp_print_bank_summary(const jp_template_bank_t* bank) {
    double mean_nbox = (double)bank->nboxes_total / bank->ntemplates;
    printf("Template bank:              %d templates, %d boxcars (mean %.2f, max %d per template), max kernel length %d bins\n",
           bank->ntemplates, bank->nboxes_total, mean_nbox, bank->max_nbox, bank->max_length);
}

/* ------------------------------------------------------------------------- */
/*  Input: .inf / .fft, normalisation, decimation                            */
/* ------------------------------------------------------------------------- */

// Returns tsamp in seconds (0 on failure)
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

// Read interleaved complex float32 .fft file. Returns number of complex bins.
static inline float* jp_read_fft(const char* filepath, long* num_complex) {
    FILE* f = fopen(filepath, "rb");
    if (!f) { perror("Error opening file"); return NULL; }
    fseek(f, 0, SEEK_END);
    long filesize = ftell(f);
    fseek(f, 0, SEEK_SET);
    size_t num_floats = filesize / sizeof(float);
    float* data = (float*)malloc(sizeof(float) * num_floats);
    size_t n = fread(data, sizeof(float), num_floats, f);
    fclose(f);
    if (n % 2 != 0) {
        fprintf(stderr, "Data file does not contain an even number of floats\n");
        free(data);
        return NULL;
    }
    *num_complex = (long)(n / 2);
    return data;
}

#define JP_ELEM_SWAP(a,b) { float t_=(a);(a)=(b);(b)=t_; }
// Quickselect lower median (Numerical Recipes, as in PULSCAN). Reorders arr.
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

// PULSCAN CPU normalisation: per chunk median/MAD of real and imaginary parts
// separately, then |X|^2. DC bin set to 0.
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

// Harmonic "decimation" sum, generalising PULSCAN:
//   X_j = sum_{h=1..H} sum_{k=0..h-1} P[h*j + k],   j < N/H
// A signal drifting z bins at the fundamental drifts z bins in X for every
// harmonic, so the same jerk template is valid for all harmonic stages.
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
    return 0;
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

static const char* jerk_pulscan_frame __attribute__((unused)) =
"    .          .     .     *        .   .   .     .\n"
"         " BOLD "___________      . __" RESET " .  .   *  .   .  .  .     .\n"
"    . *   " BOLD "_____  __ \\__+ __/ /_____________ _____" RESET " .    " FLASHING "*" RESET "  .\n"
"  +    .   " BOLD "___  /_/ / / / / / ___/ ___/ __ `/ __ \\" RESET "     + .\n"
" .          " BOLD "_  ____/ /_/ / (__  ) /__/ /_/ / / / /" RESET " .  *     . \n"
"       .    " BOLD "/_/ *  \\__,_/_/____/\\___/\\__,_/_/ /_/" RESET "    \n"
"    *    +     .     .     . +     .     +   .      *   +\n"
"                 " BOLD "J E R K" RESET "   (recursive boxcar)\n"
"  Based on PULSCAN: J. White, K. Adamek, J. Roy, S. Ransom, W. Armour 2023\n\n";

#endif // JERK_COMMON_H
