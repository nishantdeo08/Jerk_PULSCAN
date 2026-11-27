# Makefile for Jerk PULSCAN v3
#
#   make cpu          -> ./jerk_pulscan       (C + OpenMP)
#   make gpu          -> ./jerk_pulscan_gpu   (CUDA; set ARCH, e.g. make gpu ARCH=sm_80)
#   make all          -> both
#   python3 jerk_pulscan.py ...               (Python reference, needs numpy + scipy)
#
# ARCH defaults to "native" (needs CUDA >= 11.6); older toolkits: ARCH=sm_75 etc.
# MARCH=-march=native tunes the CPU build for this machine; set MARCH= for portable binaries.

CC    ?= gcc
NVCC  ?= nvcc
ARCH  ?= native
MARCH ?= -march=native

CFLAGS     = -O3 $(MARCH) -ffp-contract=off -Wall -Wextra -fopenmp
NVCC_FLAGS = -O3 -arch=$(ARCH) --use_fast_math -lineinfo -Xcompiler "-O3 $(MARCH) -fopenmp" -lgomp

all: cpu gpu

cpu: jerk_pulscan

gpu: jerk_pulscan_gpu

jerk_pulscan: jerk_pulscan.c jerk_common.h jerk_refine.h
	$(CC) $(CFLAGS) jerk_pulscan.c -o jerk_pulscan -lm

jerk_pulscan_gpu: jerk_pulscan_gpu.cu jerk_common.h jerk_refine.h
	$(NVCC) jerk_pulscan_gpu.cu -o jerk_pulscan_gpu $(NVCC_FLAGS) -lm

clean:
	rm -f jerk_pulscan jerk_pulscan_gpu

.PHONY: all cpu gpu clean
