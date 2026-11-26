// Jerk PULSCAN - CPU (OpenMP) version
//
// Reads a PRESTO .fft file and searches the normalised power spectrum with a
// bank of "recursive boxcar" jerk templates: each template is a sum of n
// boxcars of different widths (see jerk_common.h), convolved over the spectrum.
//
// Convolution: for a template K = sum_k a_k * Box(start_k, width_k)
//     y[i] = sum_k a_k * ( C[i + start_k + width_k] - C[i + start_k] )
// where C is the running (recursive) sum C[j+1] = C[j] + X[j] of the spectrum.
// Each boxcar therefore costs two reads, independent of its width.
//
// As in PULSCAN, the spectrum is split into chunks of -chunkwidth bins and the
// maximum of y over each chunk is kept for every template.
//
// Based on PULSCAN by J. White et al. (2023)

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include "jerk_common.h"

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
    printf("Required arguments:\n");
    printf("\tfile [string]\t\t\tInput .fft file (e.g. output of PRESTO realfft) with matching .inf\n");
    printf("Optional arguments:\n");
    printf("\t-ncpus [int]\t\t\tNumber of OpenMP threads (default 1)\n");
    printf("\t-zmax [int]\t\t\tMax z = fdot*T^2 in bins (default 200)\n");
    printf("\t-zstep [int]\t\t\tStep in z (default 2)\n");
    printf("\t-wmax [int]\t\t\tMax |w| = |fddot|*T^3 in bins (default 600, 0 = acceleration-only search)\n");
    printf("\t-wstep [int]\t\t\tStep in w (default 20)\n");
    printf("\t-nbox [int]\t\t\tNumber of boxcars per recursive-boxcar template (default 4)\n");
    printf("\t-numharm [int]\t\t\tMax number of harmonics to sum (default 1)\n");
    printf("\t-sigma [float]\t\t\tSigma threshold for output (default 2.0)\n");
    printf("\t-chunkwidth [int]\t\tChunk width in bins; one candidate per template per chunk (default 32768)\n");
    printf("\t-normalizechunkwidth [int]\tChunk size for median/MAD normalisation (default zmax*30)\n");
    printf("\t-templates [file]\t\tRead templates from file instead of building the (z,w) grid\n");
    printf("\t-dumptemplates [file]\t\tWrite the template bank to file and exit\n");
    printf("\nWith -nbox 1 -wmax 0 the search reduces to PULSCAN's plain boxcar search.\n");
}

int main(int argc, char* argv[]) {
    double t_program = omp_get_wtime();
    printf("%s\n", jerk_pulscan_frame);

    if (argc < 2) { usage(argv[0]); return 1; }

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
    const char* template_file = get_str_arg(argc, argv, "-templates");
    const char* dump_file = get_str_arg(argc, argv, "-dumptemplates");

    if (norm_chunk < 1) norm_chunk = 6000;
    if (numharm < 1 || numharm > 16) { printf("ERROR: -numharm must be between 1 and 16\n"); return 1; }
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
    jp_print_bank_summary(&bank);
    printf("Building templates took    %f seconds\n", omp_get_wtime() - t0);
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
    double T = (double)N * tsamp * 2.0;   // observation time, as in PULSCAN

    t0 = omp_get_wtime();
    float* P = jp_normalised_powers(raw, N, norm_chunk);
    free(raw);
    printf("Normalizing the data took  %f seconds using %d thread(s)\n", omp_get_wtime() - t0, ncpus);

    long max_cands = 0;
    jp_candidate_t* cands = NULL;
    long ncands = 0;
    const int Lmax = bank.max_length;

    printf("------------- Beginning Search -------------\n");
    for (int H = 1; H <= numharm; H++) {
        t0 = omp_get_wtime();
        long N_h;
        float* Xs = jp_harmonic_sum(P, N, H, &N_h);
        // zero-pad by the longest kernel so every window is in bounds
        float* X = (float*)calloc(N_h + Lmax + 1, sizeof(float));
        memcpy(X, Xs, sizeof(float) * N_h);
        free(Xs);
        if (H > 1) printf("Harmonic sum (%dx) took     %f seconds\n", H, omp_get_wtime() - t0);

        long num_chunks = (N_h + chunkwidth - 1) / chunkwidth;
        double num_trials = (double)N_h * bank.trials_factor;

        double* best_y = (double*)malloc(sizeof(double) * bank.ntemplates * num_chunks);
        long* best_i = (long*)malloc(sizeof(long) * bank.ntemplates * num_chunks);

        t0 = omp_get_wtime();
        #pragma omp parallel
        {
            double* C = (double*)malloc(sizeof(double) * (chunkwidth + Lmax + 1));
            double* y = (double*)malloc(sizeof(double) * chunkwidth);

            #pragma omp for schedule(dynamic)
            for (long c = 0; c < num_chunks; c++) {
                long base = c * chunkwidth;
                int cw = (base + chunkwidth <= N_h) ? chunkwidth : (int)(N_h - base);

                // running (recursive) sum over chunk + halo
                C[0] = 0.0;
                for (int j = 0; j < cw + Lmax; j++) C[j + 1] = C[j] + (double)X[base + j];

                for (int t = 0; t < bank.ntemplates; t++) {
                    const jp_template_t* tp = &bank.templates[t];
                    const jp_box_t* bx = bank.boxes + tp->first_box;

                    for (int i = 0; i < cw; i++) y[i] = 0.0;
                    for (int b = 0; b < tp->nbox; b++) {
                        const int s = bx[b].start;
                        const int e = bx[b].start + bx[b].width;
                        const double a = (double)bx[b].weight;
                        const double* Cs = C + s;
                        const double* Ce = C + e;
                        for (int i = 0; i < cw; i++) y[i] += a * (Ce[i] - Cs[i]);
                    }

                    double m = -INFINITY;
                    int mi = 0;
                    for (int i = 0; i < cw; i++) if (y[i] > m) { m = y[i]; mi = i; }
                    best_y[(long)t * num_chunks + c] = m;
                    best_i[(long)t * num_chunks + c] = base + mi;
                }
            }
            free(C);
            free(y);
        }
        printf("Searching (harmonic %d) took %f seconds using %d thread(s)\n", H, omp_get_wtime() - t0, ncpus);

        // ---------------- significance ----------------
        t0 = omp_get_wtime();
        double* thr = (double*)malloc(sizeof(double) * bank.ntemplates);
        #pragma omp parallel for schedule(dynamic)
        for (int t = 0; t < bank.ntemplates; t++)
            thr[t] = jp_power_threshold(&bank.templates[t], H, num_trials, sigma_threshold);

        for (int t = 0; t < bank.ntemplates; t++) {
            const jp_template_t* tp = &bank.templates[t];
            for (long c = 0; c < num_chunks; c++) {
                double yv = best_y[(long)t * num_chunks + c];
                if (yv < thr[t]) continue;
                double sig = jp_candidate_sigma(yv, tp, H, num_trials);
                if (sig <= sigma_threshold) continue;
                if (ncands == max_cands) {
                    max_cands = max_cands ? 2 * max_cands : 4096;
                    cands = (jp_candidate_t*)realloc(cands, sizeof(jp_candidate_t) * max_cands);
                }
                jp_candidate_t* cd = &cands[ncands++];
                cd->sigma = sig;
                cd->power = yv * tp->s1 / tp->s2;   // chi^2-equivalent power y/c (= PULSCAN power when w = 0)
                cd->index = best_i[(long)t * num_chunks + c];
                cd->r = (double)cd->index + tp->rmid_offset;
                cd->z = tp->z;
                cd->w = tp->w;
                cd->harmonic = H;
                cd->template_id = t;
            }
        }
        printf("Producing output took      %f seconds\n", omp_get_wtime() - t0);

        free(thr);
        free(best_y);
        free(best_i);
        free(X);
    }

    char outname[1024];
    jp_output_filename(outname, sizeof(outname), fftfile, "cpu", zmax, wmax, numharm, nbox);
    jp_write_candidates(outname, cands, ncands, T);

    printf("--------------------------------------------\n");
    printf("Total time spent was       " GREEN "%f seconds" RESET "\n", omp_get_wtime() - t_program);
    printf("%ld candidates written to %s\n", ncands, outname);

    free(cands);
    free(P);
    jp_free_template_bank(&bank);
    return 0;
}
