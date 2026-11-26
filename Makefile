# Makefile for Jerk PULSCAN
#
#   make cpu          -> ./jerk_pulscan       (C + OpenMP)
#   make gpu          -> ./jerk_pulscan_gpu   (CUDA; set ARCH, e.g. make gpu ARCH=sm_90)
#   make all          -> both
#   python3 jerk_pulscan.py ...               (Python reference, needs numpy + scipy)

CC    ?= gcc
NVCC  ?= nvcc
ARCH  ?= native

CFLAGS     = -O3 -Wall -fopenmp
NVCC_FLAGS = -O3 -arch=$(ARCH) --use_fast_math -lineinfo -Xcompiler "-O3 -fopenmp" -lgomp

all: cpu gpu

cpu: jerk_pulscan

gpu: jerk_pulscan_gpu

jerk_pulscan: jerk_pulscan.c jerk_common.h
	$(CC) $(CFLAGS) jerk_pulscan.c -o jerk_pulscan -lm

jerk_pulscan_gpu: jerk_pulscan_gpu.cu jerk_common.h
	$(NVCC) jerk_pulscan_gpu.cu -o jerk_pulscan_gpu $(NVCC_FLAGS) -lm

clean:
	rm -f jerk_pulscan jerk_pulscan_gpu

.PHONY: all cpu gpu clean
