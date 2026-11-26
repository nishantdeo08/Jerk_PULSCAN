// Jerk PULSCAN - GPU (CUDA) version
//
// Pipeline (all on the GPU except template building and final significance):
//   1. separate real/imag, median-of-medians normalisation   (as PULSCAN GPU)
//      or, with -cpunorm 1, exact PULSCAN-CPU normalisation on the host
//   2. |X|^2, harmonic sums for numharm = 1..H
//   3. recursive-boxcar search: each block takes a tile of TILE spectral bins
//      plus a halo of Lmax bins into shared memory, builds the running sum
//      C[j+1] = C[j] + X[j] (block scan), then for a group of templates
//      evaluates
//            y[i] = sum_k a_k * (C[i + s_k + w_k] - C[i + s_k])
//      and keeps the maximum per (template, chunk) with a 64-bit atomicMax on
//      a packed (power, index) key - so the candidate granularity is exactly
//      the CPU version's -chunkwidth.
//   4. host: sigma for every (template, chunk) maximum above threshold
//
// The running sums are kept in float with the expected mean (2 * D) removed
// before the scan, so the partial sums stay small and precise.
//
// Based on PULSCAN by J. White et al. (2023)

#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <chrono>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "jerk_common.h"

#define TILE 1024                 // spectral bins searched per block
#define THREADS 256               // threads per block (search kernel)
#define TEMPLATES_PER_BLOCK 32    // templates evaluated per block
#define MAX_NBOX_GPU 64           // max boxcars per template staged in shared memory

#define CUDA_CHECK(call) do { \
    cudaError_t err_ = (call); \
    if (err_ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); \
        exit(1); \
    } } while (0)

/* ------------------------------------------------------------------------- */
/*  Preprocessing kernels (from PULSCAN GPU)                                 */
/* ------------------------------------------------------------------------- */

__global__ void wakeGPUKernel() {}

__global__ void separateRealAndImaginaryComponents(const float2* raw, float* re, float* im, long n) {
    long g = (long)blockDim.x * blockIdx.x + threadIdx.x;
    if (g < n) {
        float2 v = raw[g];
        re[g] = v.x;
        im[g] = v.y;
    }
}

// PULSCAN's median-of-medians normalisation. Hardcoded: blockDim.x = 1024,
// 4096 elements per block, array length a multiple of 4096.
__global__ void medianOfMediansNormalisation(float* globalArray) {
    __shared__ float medianArray[4096];
    __shared__ float madArray[4096];
    __shared__ float normalisedArray[4096];

    int l = threadIdx.x;
    long gidx = (long)blockDim.x * blockIdx.x * 4 + threadIdx.x;

    for (int k = 0; k < 4; k++) {
        float v = globalArray[gidx + 1024 * k];
        medianArray[l + 1024 * k] = v;
        madArray[l + 1024 * k] = v;
        normalisedArray[l + 1024 * k] = v;
    }
    __syncthreads();

    float a, b, c, d, mn, mx;
    for (int up = 1024; up > 0; up >>= 2) {
        if (l < up) {
            a = medianArray[l]; b = medianArray[l + up]; c = medianArray[l + up * 2]; d = medianArray[l + up * 3];
            mn = fminf(fminf(fminf(a, b), c), d);
            mx = fmaxf(fmaxf(fmaxf(a, b), c), d);
            medianArray[l] = (a + b + c + d - mn - mx) * 0.5f;
        }
        __syncthreads();
    }
    float median = medianArray[0];
    __syncthreads();

    for (int k = 0; k < 4; k++) madArray[l + 1024 * k] = fabsf(madArray[l + 1024 * k] - median);
    __syncthreads();

    for (int up = 1024; up > 0; up >>= 2) {
        if (l < up) {
            a = madArray[l]; b = madArray[l + up]; c = madArray[l + up * 2]; d = madArray[l + up * 3];
            mn = fminf(fminf(fminf(a, b), c), d);
            mx = fmaxf(fmaxf(fmaxf(a, b), c), d);
            madArray[l] = (a + b + c + d - mn - mx) * 0.5f;
        }
        __syncthreads();
    }
    float mad = madArray[0] * 1.4826f;
    __syncthreads();

    for (int k = 0; k < 4; k++)
        globalArray[gidx + 1024 * k] = (normalisedArray[l + 1024 * k] - median) / mad;
}

__global__ void magnitudeSquared(const float* re, const float* im, float* P, long n) {
    long g = (long)blockDim.x * blockIdx.x + threadIdx.x;
    if (g < n) P[g] = re[g] * re[g] + im[g] * im[g];
}

// X_j = sum_{h=1..H} sum_{k<h} P[h j + k]   (same order of additions as the CPU)
__global__ void harmonicSum(const float* P, float* X, long n, int H) {
    long j = (long)blockDim.x * blockIdx.x + threadIdx.x;
    if (j < n) {
        float acc = 0.0f;
        for (int h = 1; h <= H; h++) {
            float part = 0.0f;
            for (int k = 0; k < h; k++) part += P[(long)h * j + k];
            acc += part;
        }
        X[j] = acc;
    }
}

/* ------------------------------------------------------------------------- */
/*  Recursive boxcar search kernel                                           */
/* ------------------------------------------------------------------------- */

__device__ __forceinline__ unsigned long long warpMaxU64(unsigned long long v) {
    for (int off = 16; off > 0; off >>= 1) {
        unsigned long long o = __shfl_down_sync(0xffffffff, v, off);
        v = (o > v) ? o : v;
    }
    return v;
}

__global__ void __launch_bounds__(THREADS)
jerkRecursiveBoxcarSearch(const float* __restrict__ X, long N_h,
                          const int* __restrict__ tFirstBox, const int* __restrict__ tNBox,
                          const int* __restrict__ boxStart, const int* __restrict__ boxWidth,
                          const float* __restrict__ boxWeight,
                          int ntemplates, int Lmax, float offset,
                          int chunkwidth, long nchunks,
                          unsigned long long* __restrict__ chunkBest) {
    extern __shared__ float C[];                     // TILE + Lmax + 1
    __shared__ float warpTot[THREADS / 32];
    __shared__ unsigned long long warpBest[THREADS / 32];
    __shared__ int   sStart[MAX_NBOX_GPU];
    __shared__ int   sWidth[MAX_NBOX_GPU];
    __shared__ float sWeight[MAX_NBOX_GPU];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const long base = (long)blockIdx.x * TILE;
    const int M = TILE + Lmax;

    // ---- load tile + halo, mean removed (zero padding beyond N_h) ----
    for (int j = tid; j < M; j += THREADS) {
        long g = base + j;
        C[j + 1] = ((g < N_h) ? X[g] : 0.0f) - offset;
    }
    if (tid == 0) C[0] = 0.0f;
    __syncthreads();

    // ---- running sum (block scan): serial per-thread segment + warp scans ----
    const int seg = (M + THREADS - 1) / THREADS;
    const int s0 = min(tid * seg, M);
    const int s1 = min(s0 + seg, M);
    float run = 0.0f;
    for (int j = s0; j < s1; j++) { run += C[j + 1]; C[j + 1] = run; }

    float v = run;
    for (int off = 1; off < 32; off <<= 1) {
        float o = __shfl_up_sync(0xffffffff, v, off);
        if (lane >= off) v += o;
    }
    if (lane == 31) warpTot[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < THREADS / 32) ? warpTot[lane] : 0.0f;
        for (int off = 1; off < 32; off <<= 1) {
            float o = __shfl_up_sync(0xffffffff, t, off);
            if (lane >= off) t += o;
        }
        if (lane < THREADS / 32) warpTot[lane] = t;
    }
    __syncthreads();
    const float excl = (v - run) + ((warp > 0) ? warpTot[warp - 1] : 0.0f);
    for (int j = s0; j < s1; j++) C[j + 1] += excl;
    __syncthreads();

    // ---- evaluate this block's templates ----
    const long chunk = base / chunkwidth;
    const int t0 = blockIdx.y * TEMPLATES_PER_BLOCK;
    const int t1 = min(t0 + TEMPLATES_PER_BLOCK, ntemplates);

    for (int t = t0; t < t1; t++) {
        const int nb = tNBox[t];
        if (tid < nb) {
            int fb = tFirstBox[t];
            sStart[tid] = boxStart[fb + tid];
            sWidth[tid] = boxWidth[fb + tid];
            sWeight[tid] = boxWeight[fb + tid];
        }
        __syncthreads();

        unsigned long long best = 0ull;
        for (int i = tid; i < TILE; i += THREADS) {
            long g = base + i;
            if (g >= N_h) break;
            float y = 0.0f;
            for (int b = 0; b < nb; b++) {
                const int s = i + sStart[b];
                const int w = sWidth[b];
                y += sWeight[b] * ((C[s + w] - C[s]) + offset * (float)w);
            }
            y = fmaxf(y, 0.0f);
            // larger power wins; on ties the smaller index wins (as on the CPU)
            unsigned long long key = ((unsigned long long)__float_as_uint(y) << 32) |
                                     (unsigned long long)(0xFFFFFFFFu - (unsigned int)g);
            best = (key > best) ? key : best;
        }
        best = warpMaxU64(best);
        if (lane == 0) warpBest[warp] = best;
        __syncthreads();
        if (warp == 0) {
            unsigned long long m = (lane < THREADS / 32) ? warpBest[lane] : 0ull;
            m = warpMaxU64(m);
            if (lane == 0 && m != 0ull) atomicMax(&chunkBest[(long)t * nchunks + chunk], m);
        }
        __syncthreads();
    }
}

/* ------------------------------------------------------------------------- */
/*  Host                                                                     */
/* ------------------------------------------------------------------------- */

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
    printf("\t-zmax [int]\t\t\tMax z (default 200)\n");
    printf("\t-zstep [int]\t\t\tStep in z (default 2)\n");
    printf("\t-wmax [int]\t\t\tMax |w| (default 600, 0 = acceleration-only)\n");
    printf("\t-wstep [int]\t\t\tStep in w (default 20)\n");
    printf("\t-nbox [int]\t\t\tBoxcars per recursive-boxcar template (default 4)\n");
    printf("\t-numharm [int]\t\t\tMax harmonics summed (default 1)\n");
    printf("\t-sigma [float]\t\t\tSigma threshold (default 2.0)\n");
    printf("\t-chunkwidth [int]\t\tChunk width, multiple of %d (default 32768)\n", TILE);
    printf("\t-cpunorm [0|1]\t\t\t1 = exact PULSCAN-CPU median/MAD normalisation on the host (default 0 = GPU median-of-medians)\n");
    printf("\t-normalizechunkwidth [int]\tChunk size for -cpunorm 1 (default zmax*30)\n");
    printf("\t-ncpus [int]\t\t\tHost threads for normalisation/significance (default 1)\n");
    printf("\t-templates [file]\t\tRead templates from file\n");
    printf("\t-dumptemplates [file]\t\tWrite templates to file and exit\n");
}

static float elapsed_ms(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.0f;
    cudaEventSynchronize(b);
    cudaEventElapsedTime(&ms, a, b);
    return ms;
}

int main(int argc, char* argv[]) {
    printf("%s\n", jerk_pulscan_frame);
    if (argc < 2) { usage(argv[0]); return 1; }

    auto t_prog = std::chrono::high_resolution_clock::now();
    const char* fftfile = argv[1];
    int zmax       = get_int_arg(argc, argv, "-zmax", 200);
    int zstep      = get_int_arg(argc, argv, "-zstep", 2);
    int wmax       = get_int_arg(argc, argv, "-wmax", 600);
    int wstep      = get_int_arg(argc, argv, "-wstep", 20);
    int nbox       = get_int_arg(argc, argv, "-nbox", 4);
    int numharm    = get_int_arg(argc, argv, "-numharm", 1);
    double sigma_threshold = get_double_arg(argc, argv, "-sigma", 2.0);
    int chunkwidth = get_int_arg(argc, argv, "-chunkwidth", 32768);
    int cpunorm    = get_int_arg(argc, argv, "-cpunorm", 0);
    int norm_chunk = get_int_arg(argc, argv, "-normalizechunkwidth", zmax * 30);
    int ncpus      = get_int_arg(argc, argv, "-ncpus", 1);
    const char* template_file = get_str_arg(argc, argv, "-templates");
    const char* dump_file = get_str_arg(argc, argv, "-dumptemplates");
#ifdef _OPENMP
    omp_set_num_threads(ncpus);
#else
    (void)ncpus;
#endif
    if (norm_chunk < 1) norm_chunk = 6000;

    if (chunkwidth < TILE || chunkwidth % TILE != 0) {
        printf("ERROR: -chunkwidth must be a positive multiple of %d for the GPU version\n", TILE);
        return 1;
    }
    if (numharm < 1 || numharm > 16) { printf("ERROR: -numharm must be between 1 and 16\n"); return 1; }

    // ---------------- template bank ----------------
    auto tc = std::chrono::high_resolution_clock::now();
    jp_template_bank_t bank;
    if (template_file) {
        if (jp_read_template_bank(template_file, &bank)) return 1;
        printf("Read %d templates from %s\n", bank.ntemplates, template_file);
    } else {
        jp_build_template_bank(&bank, zmax, zstep, wmax, wstep, nbox);
    }
    jp_print_bank_summary(&bank);
    printf("Building templates took:                %f ms\n",
           std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tc).count());
    if (dump_file) {
        int rc = jp_write_template_bank(dump_file, &bank);
        if (!rc) printf("Templates written to %s\n", dump_file);
        jp_free_template_bank(&bank);
        return rc;
    }
    if (bank.max_nbox > MAX_NBOX_GPU) {
        printf("ERROR: templates have up to %d boxcars, GPU version supports %d\n", bank.max_nbox, MAX_NBOX_GPU);
        return 1;
    }
    const int Lmax = bank.max_length;
    size_t shmem = sizeof(float) * (TILE + Lmax + 1);
    if (shmem > 48 * 1024) {
        printf("ERROR: longest kernel (%d bins) needs %zu bytes of shared memory (> 48 KB). Reduce -zmax/-wmax.\n", Lmax, shmem);
        return 1;
    }

    // ---------------- GPU init + input ----------------
    tc = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaFree(0));
    wakeGPUKernel<<<1, 1>>>();
    CUDA_CHECK(cudaDeviceSynchronize());
    printf("GPU initialisation took:                %f ms\n",
           std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tc).count());

    double tsamp = jp_read_tsamp_from_inf(fftfile);
    if (tsamp == 0.0) { printf(RED "ERROR" RESET ": could not read tsamp from the .inf file\n"); return 1; }
    tc = std::chrono::high_resolution_clock::now();
    long N_file;
    float* raw = jp_read_fft(fftfile, &N_file);
    if (!raw) return 1;
    printf("Reading file took:                      %f ms\n",
           std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tc).count());
    double T = (double)N_file * tsamp * 2.0;   // physical observation time (full file)

    cudaEvent_t e0, e1, gpu0, gpu1;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&gpu0); cudaEventCreate(&gpu1);

    long N;
    float* P_d;
    if (cpunorm) {
        // exact PULSCAN CPU normalisation (identical to jerk_pulscan.c / .py)
        tc = std::chrono::high_resolution_clock::now();
        N = N_file;
        float* P = jp_normalised_powers(raw, N, norm_chunk);
        printf("Host normalisation took:                %f ms\n",
               std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tc).count());
        cudaEventRecord(gpu0);
        CUDA_CHECK(cudaMalloc(&P_d, sizeof(float) * N));
        CUDA_CHECK(cudaMemcpy(P_d, P, sizeof(float) * N, cudaMemcpyHostToDevice));
        free(P);
    } else {
        // PULSCAN GPU path: length truncated to a multiple of 4096 complex bins
        N = N_file - (N_file % 4096);
        cudaEventRecord(gpu0);
        float *raw_d, *re_d, *im_d;
        CUDA_CHECK(cudaMalloc(&raw_d, sizeof(float) * 2 * N));
        CUDA_CHECK(cudaMalloc(&re_d, sizeof(float) * N));
        CUDA_CHECK(cudaMalloc(&im_d, sizeof(float) * N));
        CUDA_CHECK(cudaMalloc(&P_d, sizeof(float) * N));
        cudaEventRecord(e0);
        CUDA_CHECK(cudaMemcpy(raw_d, raw, sizeof(float) * 2 * N, cudaMemcpyHostToDevice));
        cudaEventRecord(e1);
        printf("Copying data to GPU took:               %f ms\n", elapsed_ms(e0, e1));

        cudaEventRecord(e0);
        separateRealAndImaginaryComponents<<<(N + 255) / 256, 256>>>((float2*)raw_d, re_d, im_d, N);
        medianOfMediansNormalisation<<<N / 4096, 1024>>>(re_d);
        medianOfMediansNormalisation<<<N / 4096, 1024>>>(im_d);
        magnitudeSquared<<<(N + 1023) / 1024, 1024>>>(re_d, im_d, P_d, N);
        CUDA_CHECK(cudaGetLastError());
        cudaEventRecord(e1);
        printf("Normalisation + magnitude took:         %f ms\n", elapsed_ms(e0, e1));
        cudaFree(raw_d); cudaFree(re_d); cudaFree(im_d);
    }
    free(raw);
    CUDA_CHECK(cudaMemset(P_d, 0, sizeof(float)));   // zero the DC bin

    // ---------------- templates to device ----------------
    int nt = bank.ntemplates, nbt = bank.nboxes_total;
    int* h_tFirst = (int*)malloc(sizeof(int) * nt);
    int* h_tN = (int*)malloc(sizeof(int) * nt);
    int* h_bS = (int*)malloc(sizeof(int) * nbt);
    int* h_bW = (int*)malloc(sizeof(int) * nbt);
    float* h_bA = (float*)malloc(sizeof(float) * nbt);
    for (int t = 0; t < nt; t++) { h_tFirst[t] = bank.templates[t].first_box; h_tN[t] = bank.templates[t].nbox; }
    for (int b = 0; b < nbt; b++) { h_bS[b] = bank.boxes[b].start; h_bW[b] = bank.boxes[b].width; h_bA[b] = bank.boxes[b].weight; }
    int *d_tFirst, *d_tN, *d_bS, *d_bW;
    float* d_bA;
    CUDA_CHECK(cudaMalloc(&d_tFirst, sizeof(int) * nt));
    CUDA_CHECK(cudaMalloc(&d_tN, sizeof(int) * nt));
    CUDA_CHECK(cudaMalloc(&d_bS, sizeof(int) * nbt));
    CUDA_CHECK(cudaMalloc(&d_bW, sizeof(int) * nbt));
    CUDA_CHECK(cudaMalloc(&d_bA, sizeof(float) * nbt));
    cudaMemcpy(d_tFirst, h_tFirst, sizeof(int) * nt, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tN, h_tN, sizeof(int) * nt, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bS, h_bS, sizeof(int) * nbt, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bW, h_bW, sizeof(int) * nbt, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bA, h_bA, sizeof(float) * nbt, cudaMemcpyHostToDevice);

    float* X_d;
    CUDA_CHECK(cudaMalloc(&X_d, sizeof(float) * N));

    jp_candidate_t* cands = NULL;
    long ncands = 0, max_cands = 0;
    float search_ms_total = 0.0f;

    for (int H = 1; H <= numharm; H++) {
        long N_h = N / H;
        long nchunks = (N_h + chunkwidth - 1) / chunkwidth;
        long ntiles = (N_h + TILE - 1) / TILE;
        double num_trials = (double)N_h * bank.trials_factor;
        float offset = (float)(H * (H + 1));   // mean of X = 2 * D, D = H(H+1)/2

        cudaEventRecord(e0);
        harmonicSum<<<(N_h + 255) / 256, 256>>>(P_d, X_d, N_h, H);

        unsigned long long* best_d;
        size_t nbest = (size_t)nt * nchunks;
        CUDA_CHECK(cudaMalloc(&best_d, sizeof(unsigned long long) * nbest));
        CUDA_CHECK(cudaMemset(best_d, 0, sizeof(unsigned long long) * nbest));

        dim3 grid((unsigned)ntiles, (unsigned)((nt + TEMPLATES_PER_BLOCK - 1) / TEMPLATES_PER_BLOCK));
        jerkRecursiveBoxcarSearch<<<grid, THREADS, shmem>>>(X_d, N_h, d_tFirst, d_tN, d_bS, d_bW, d_bA,
                                                            nt, Lmax, offset, chunkwidth, nchunks, best_d);
        CUDA_CHECK(cudaGetLastError());
        cudaEventRecord(e1);
        float ms = elapsed_ms(e0, e1);
        search_ms_total += ms;
        printf("Recursive boxcar search (harmonic %d):  %f ms  (%ld tiles x %d templates)\n", H, ms, ntiles, nt);

        unsigned long long* best_h = (unsigned long long*)malloc(sizeof(unsigned long long) * nbest);
        CUDA_CHECK(cudaMemcpy(best_h, best_d, sizeof(unsigned long long) * nbest, cudaMemcpyDeviceToHost));
        cudaFree(best_d);

        // ---- significance on the host ----
        tc = std::chrono::high_resolution_clock::now();
        double* thr = (double*)malloc(sizeof(double) * nt);
        #pragma omp parallel for schedule(dynamic)
        for (int t = 0; t < nt; t++) thr[t] = jp_power_threshold(&bank.templates[t], H, num_trials, sigma_threshold);

        for (int t = 0; t < nt; t++) {
            const jp_template_t* tp = &bank.templates[t];
            for (long c = 0; c < nchunks; c++) {
                unsigned long long key = best_h[(size_t)t * nchunks + c];
                if (key == 0ull) continue;
                unsigned int ybits = (unsigned int)(key >> 32);
                float yf;
                memcpy(&yf, &ybits, sizeof(float));
                double y = (double)yf;
                if (y < thr[t]) continue;
                double sig = jp_candidate_sigma(y, tp, H, num_trials);
                if (sig <= sigma_threshold) continue;
                if (ncands == max_cands) {
                    max_cands = max_cands ? 2 * max_cands : 4096;
                    cands = (jp_candidate_t*)realloc(cands, sizeof(jp_candidate_t) * max_cands);
                }
                jp_candidate_t* cd = &cands[ncands++];
                cd->sigma = sig;
                cd->power = y * tp->s1 / tp->s2;
                cd->index = (long)(0xFFFFFFFFu - (unsigned int)(key & 0xFFFFFFFFull));
                cd->r = (double)cd->index + tp->rmid_offset;
                cd->z = tp->z;
                cd->w = tp->w;
                cd->harmonic = H;
                cd->template_id = t;
            }
        }
        free(thr);
        free(best_h);
        printf("Significance (harmonic %d) took:        %f ms\n", H,
               std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tc).count());
    }
    cudaEventRecord(gpu1);
    cudaEventSynchronize(gpu1);
    printf("Total recursive boxcar search time:     %f ms\n", search_ms_total);

    char outname[1024];
    jp_output_filename(outname, sizeof(outname), fftfile, cpunorm ? "gpu_cpunorm" : "gpu", zmax, wmax, numharm, nbox);
    jp_write_candidates(outname, cands, ncands, T);

    printf("--------------------------------------------\n");
    printf("Total time spent was                    " GREEN "%f ms" RESET "\n",
           std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_prog).count());
    printf("%ld candidates written to %s\n", ncands, outname);

    cudaFree(P_d); cudaFree(X_d);
    cudaFree(d_tFirst); cudaFree(d_tN); cudaFree(d_bS); cudaFree(d_bW); cudaFree(d_bA);
    free(h_tFirst); free(h_tN); free(h_bS); free(h_bW); free(h_bA);
    free(cands);
    jp_free_template_bank(&bank);
    return 0;
}
