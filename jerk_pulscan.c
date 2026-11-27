// Jerk PULSCAN v2 - CPU (OpenMP) version
//
// Reads a PRESTO .fft file and searches the normalised power spectrum with a bank of
// "recursive boxcar" jerk templates (see jerk_common.h). For a template
// K = sum_k a_k * Box(start_k, width_k):
//     y[i] = sum_k a_k * ( C[i + start_k + width_k] - C[i + start_k] ),  C[j+1] = C[j] + X[j]
// so each boxcar costs two reads whatever its width. The maximum of y over each chunk
// of -chunkwidth bins is kept for every template, as in PULSCAN.
//
// v2: the chunk is processed in cache-sized sub-blocks (C and y stay in L1/L2), and the
// running sums are float32 with the mean removed first (as on the GPU), which doubles the
// SIMD width. Candidates agree with the float64 Python reference to |dsigma| <= 1e-4.
//
// Based on PULSCAN by J. White et al. (2023)

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include "jerk_common.h"
#include "jerk_refine.h"

#define BLK 2048   // sub-block of a chunk processed per template (cache blocking)

static int get_int_arg(int argc, char* argv[], const char* name, int def) {
    for (int i = 2; i < argc - 1; i++) if (strcmp(argv[i], name) == 0) return atoi(argv[i + 1]);
    return def;
}
static double get_double_arg(int argc, char* argv[], const char* name, double def) {
    for (int i = 2; i < argc - 1; i++) if (strcmp(argv[i], name) == 0) return atof(argv[i + 1]);
    return def;
}
static const char* get_str_arg(int argc, char* argv[], const char* name) {
    for (int i = 2; i < argc - 1; i++) if (strcmp(argv[i], name) == 0) return argv[i + 1];
    return NULL;
}

static void usage(const char* prog) {
    printf("USAGE: %s file.fft [options]\n", prog);
    printf("\t-ncpus [int]\t\t\tNumber of OpenMP threads (default 1)\n");
    printf("\t-zmax [int]\t\t\tMax |z| = |fdot|*T^2 at the start of the observation, in bins (default 200)\n");
    printf("\t-zstep [int]\t\t\tStep in z (default 2)\n");
    printf("\t-wmax [int]\t\t\tMax |w| = |fddot|*T^3 in bins (default 600, 0 = PULSCAN search)\n");
    printf("\t-wstep [int]\t\t\tStep in w (default 20); the w grid is centred on w = 0\n");
    printf("\t-nbox [int]\t\t\tBoxcars (levels) per jerk template (default 4)\n");
    printf("\t-numharm [int]\t\t\tMax number of harmonics to sum (default 1)\n");
    printf("\t-sigma [float]\t\t\tSigma threshold for output (default 2.0)\n");
    printf("\t-chunkwidth [int]\t\tOne candidate per template per chunk (default 32768)\n");
    printf("\t-normalizechunkwidth [int]\tChunk size for median/MAD normalisation (default zmax*30)\n");
    printf("\t-trials [calib|pulscan]\t\tcalib (default): trials calibrated on noise (cached);\n");
    printf("\t\t\t\t\tpulscan: v1/PULSCAN analytic zmax/6.95 x n_w\n");
    printf("\t-recalibrate\t\t\tIgnore the trials cache and calibrate again\n");
    printf("\t-refine [int]\t\t\tCoherently refine (r, z, w) of the N best candidate clusters (default 50, 0 = off)\n");
    printf("\t-refinesnap\t\t\tAlso fit the 4th phase derivative (snap) in the refinement: unbiased for tight orbits (T/Pb > ~0.05), larger errors\n");
    printf("\t-templates [file]\t\tRead templates from file instead of building the (z,w) grid\n");
    printf("\t-dumptemplates [file]\t\tWrite the template bank (with calibrated trials) and exit\n");
}

typedef struct { const jp_template_bank_t* bank; } cpu_ctx_t;

// Per-(template, chunk) maximum of the recursive boxcar output; optional argmax.
// X must be readable (zero-padded) up to N_h + Lmax.
static void cpu_search(const float* X, long N_h, int chunkwidth, long nchunks, const jp_template_bank_t* bank,
                       double* best_y, long* best_i) {
    const int Lmax = bank->max_length;
    const int nt = bank->ntemplates;
    // mean of X (2D) removed before the running sum, as on the GPU, so float32 is precise enough
    double mean = 0.0; { long n = N_h < 1000000 ? N_h : 1000000; for (long i = 0; i < n; i++) mean += X[i]; mean /= (n ? n : 1); }
    const float off = (float)mean;
    #pragma omp parallel
    {
        float* C = (float*)malloc(sizeof(float) * (BLK + Lmax + 1));
        float* y = (float*)malloc(sizeof(float) * BLK);
        #pragma omp for schedule(dynamic)
        for (long c = 0; c < nchunks; c++) {
            long base = c * chunkwidth;
            int cw = (base + chunkwidth <= N_h) ? chunkwidth : (int)(N_h - base);
            for (int t = 0; t < nt; t++) { best_y[(size_t)t * nchunks + c] = -INFINITY; if (best_i) best_i[(size_t)t * nchunks + c] = base; }
            for (int i0 = 0; i0 < cw; i0 += BLK) {
                const int n = (cw - i0 < BLK) ? cw - i0 : BLK;
                C[0] = 0.0f;
                for (int j = 0; j < n + Lmax; j++) C[j + 1] = C[j] + (X[base + i0 + j] - off);
                for (int t = 0; t < nt; t++) {
                    const jp_template_t* tp = &bank->templates[t];
                    const jp_box_t* bx = bank->boxes + tp->first_box;
                    float bias = 0.0f;
                    for (int b = 0; b < tp->nbox; b++) bias += bx[b].weight * off * (float)bx[b].width;
                    for (int i = 0; i < n; i++) y[i] = bias;
                    for (int b = 0; b < tp->nbox; b++) {
                        const float a = bx[b].weight;
                        const float* Cs = C + bx[b].start;
                        const float* Ce = Cs + bx[b].width;
                        for (int i = 0; i < n; i++) y[i] += a * (Ce[i] - Cs[i]);
                    }
                    float m = (float)best_y[(size_t)t * nchunks + c];
                    int mi = -1;
                    for (int i = 0; i < n; i++) if (y[i] > m) { m = y[i]; mi = i; }
                    if (mi >= 0) {
                        best_y[(size_t)t * nchunks + c] = m;
                        if (best_i) best_i[(size_t)t * nchunks + c] = base + i0 + mi;
                    }
                }
            }
        }
        free(C); free(y);
    }
}

static void cpu_search_cb(const float* X, long N_h, int H, int chunkwidth, long nchunks, double* best_y, void* ctx) {
    (void)H;
    cpu_search(X, N_h, chunkwidth, nchunks, ((cpu_ctx_t*)ctx)->bank, best_y, NULL);
}

int main(int argc, char* argv[]) {
    double t_program = omp_get_wtime();
    printf("%s\n", jerk_pulscan_frame);
    if (argc < 2 || argv[1][0] == '-') { usage(argv[0]); return 1; }

    static const char* const known[] = {"-ncpus", "-zmax", "-zstep", "-wmax", "-wstep", "-nbox", "-numharm", "-sigma",
        "-chunkwidth", "-normalizechunkwidth", "-templates", "-dumptemplates", "-trials", "-recalibrate", "-refine", "-refinesnap", NULL};
    if (jp_check_unknown_args(argc, argv, known)) return 1;

    const char* fftfile = argv[1];
    int ncpus      = get_int_arg(argc, argv, "-ncpus", 1);
    int zmax       = get_int_arg(argc, argv, "-zmax", 200);
    int zstep      = get_int_arg(argc, argv, "-zstep", 2);
    int wmax       = get_int_arg(argc, argv, "-wmax", 600);
    int wstep      = get_int_arg(argc, argv, "-wstep", 20);
    int nbox       = get_int_arg(argc, argv, "-nbox", 4);
    int numharm    = get_int_arg(argc, argv, "-numharm", 1);
    double sigma_threshold = get_double_arg(argc, argv, "-sigma", 2.0);
    int chunkwidth = get_int_arg(argc, argv, "-chunkwidth", 32768);
    int norm_chunk = get_int_arg(argc, argv, "-normalizechunkwidth", zmax * 30);
    int nrefine    = get_int_arg(argc, argv, "-refine", 50);
    int refinesnap = 0;
    for (int i = 2; i < argc; i++) if (strcmp(argv[i], "-refinesnap") == 0) refinesnap = 1;
    const char* template_file = get_str_arg(argc, argv, "-templates");
    const char* dump_file = get_str_arg(argc, argv, "-dumptemplates");
    const char* trials_opt = get_str_arg(argc, argv, "-trials");
    int recal = 0;
    for (int i = 2; i < argc; i++) if (strcmp(argv[i], "-recalibrate") == 0) recal = 1;

    if (jp_check_args(zmax, zstep, wmax, wstep, nbox, numharm, chunkwidth)) return 1;
    if (norm_chunk < 1) norm_chunk = 6000;
    omp_set_num_threads(ncpus);

    // ---------------- template bank ----------------
    double t0 = omp_get_wtime();
    jp_template_bank_t bank;
    if (template_file) {
        if (jp_read_template_bank(template_file, &bank)) return 1;
        printf("Read %d templates from %s\n", bank.ntemplates, template_file);
    } else {
        jp_build_template_bank(&bank, zmax, zstep, wmax, wstep, nbox);
    }
    if (trials_opt && strcmp(trials_opt, "pulscan") == 0) bank.trials_mode = 1;
    else if (trials_opt && strcmp(trials_opt, "calib") != 0) { printf("ERROR: -trials must be calib or pulscan\n"); return 1; }
    jp_print_bank_summary(&bank);
    printf("Building templates took    %f seconds using %d thread(s)\n", omp_get_wtime() - t0, ncpus);

    cpu_ctx_t ctx = { &bank };
    t0 = omp_get_wtime();
    jp_ensure_trials(&bank, numharm, cpu_search_cb, &ctx, recal, norm_chunk);
    jp_print_trials(&bank, numharm);
    if (omp_get_wtime() - t0 > 0.05) printf("Trials calibration took    %f seconds\n", omp_get_wtime() - t0);

    if (dump_file) {
        if (jp_write_template_bank(dump_file, &bank)) return 1;
        printf("Templates written to %s\n", dump_file);
        jp_free_template_bank(&bank);
        return 0;
    }

    // ---------------- input ----------------
    double tsamp = jp_read_tsamp_from_inf(fftfile);
    if (tsamp == 0.0) {
        printf(RED FLASHING "ERROR" RESET ": Could not find the width of each time series bin in the .inf file.\n");
        return 1;
    }
    t0 = omp_get_wtime();
    long N;
    float* raw = jp_read_fft(fftfile, &N);
    if (!raw) return 1;
    printf("Reading the data took      %f seconds using 1 thread\n", omp_get_wtime() - t0);
    double T = (double)N * tsamp * 2.0;

    t0 = omp_get_wtime();
    float* P = jp_normalised_powers(raw, N, norm_chunk);
    float* Xc = (nrefine > 0) ? jp_normalised_complex(raw, N, norm_chunk) : NULL;
    free(raw);
    printf("Normalizing the data took  %f seconds using %d thread(s)\n", omp_get_wtime() - t0, ncpus);

    long max_cands = 0, ncands = 0;
    jp_candidate_t* cands = NULL;
    const int Lmax = bank.max_length;
    const int nt = bank.ntemplates;

    printf("------------- Beginning Search -------------\n");
    for (int H = 1; H <= numharm; H++) {
        t0 = omp_get_wtime();
        long N_h;
        float* Xs = jp_harmonic_sum(P, N, H, &N_h);
        float* X = (float*)calloc(N_h + Lmax + 1, sizeof(float));
        memcpy(X, Xs, sizeof(float) * N_h);
        free(Xs);
        if (H > 1) printf("Harmonic sum (%dx) took     %f seconds\n", H, omp_get_wtime() - t0);

        long num_chunks = (N_h + chunkwidth - 1) / chunkwidth;
        double* best_y = (double*)malloc(sizeof(double) * (size_t)nt * num_chunks);
        long* best_i = (long*)malloc(sizeof(long) * (size_t)nt * num_chunks);

        t0 = omp_get_wtime();
        cpu_search(X, N_h, chunkwidth, num_chunks, &bank, best_y, best_i);
        printf("Searching (harmonic %d) took %f seconds using %d thread(s)\n", H, omp_get_wtime() - t0, ncpus);

        // ---------------- significance ----------------
        t0 = omp_get_wtime();
        double* thr = (double*)malloc(sizeof(double) * nt);
        #pragma omp parallel for schedule(dynamic)
        for (int t = 0; t < nt; t++) thr[t] = jp_power_threshold(&bank, &bank.templates[t], H, N_h, sigma_threshold);

        for (int t = 0; t < nt; t++) {
            const jp_template_t* tp = &bank.templates[t];
            for (long c = 0; c < num_chunks; c++) {
                double yv = best_y[(size_t)t * num_chunks + c];
                if (yv < thr[t]) continue;
                double sig = jp_candidate_sigma(yv, &bank, tp, H, N_h);
                if (sig <= sigma_threshold) continue;
                if (ncands == max_cands) {
                    max_cands = max_cands ? 2 * max_cands : 4096;
                    cands = (jp_candidate_t*)realloc(cands, sizeof(jp_candidate_t) * max_cands);
                }
                jp_candidate_t* cd = &cands[ncands++];
                cd->sigma = sig;
                cd->power = yv * tp->s1 / tp->s2;
                cd->index = best_i[(size_t)t * num_chunks + c];
                cd->r = (double)cd->index + tp->rmid_offset;
                cd->z = jp_report_z_start(tp->z, tp->w, zmax);   // z at the start of the observation
                cd->w = tp->w;
                cd->harmonic = H;
                cd->template_id = t;
            }
        }
        printf("Producing output took      %f seconds\n", omp_get_wtime() - t0);
        free(thr); free(best_y); free(best_i); free(X);
    }

    char outname[1024];
    jp_output_filename(outname, sizeof(outname), fftfile, "cpu", zmax, wmax, numharm, nbox);
    jp_write_candidates(outname, cands, ncands, T);

    if (Xc) {
        t0 = omp_get_wtime();
        char refname[1100];
        snprintf(refname, sizeof(refname), "%.*s.jrefined", (int)(strlen(outname) - 10), outname);
        int nr = jp_refine_and_write(refname, cands, ncands, nrefine, Xc, N, zmax, wmax, T, refinesnap);
        printf("Coherent refinement of %d candidate(s) took %f seconds -> %s\n", nr, omp_get_wtime() - t0, refname);
        free(Xc);
    }
    printf("--------------------------------------------\n");
    printf("Total time spent was       " GREEN "%f seconds" RESET "\n", omp_get_wtime() - t_program);
    printf("%ld candidates written to %s\n", ncands, outname);

    free(cands); free(P);
    jp_free_template_bank(&bank);
    return 0;
}
