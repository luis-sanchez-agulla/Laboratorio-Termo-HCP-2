CC = gcc
MPICC = mpicc
NVCC = nvcc
NVCC_CCBIN ?= g++-12
CFLAGS = -O3 -march=native -std=c11 -Wall -Wextra
NVFLAGS = -O3 -arch=sm_86 -ccbin $(NVCC_CCBIN)

all: Lab2_ej1 Lab2_ej1_double Lab2_omp Lab2_omp_double Lab2_ej3 Lab2_ej4 Lab2_ej4_rapido Lab2_ej5_techo Lab2_techo_cpu Lab2_techo_gpu Lab2_stream_cpu Lab2_stream_gpu

Lab2_ej1: Lab2_ej1.c heat.c heat.h crono.h
	$(CC) $(CFLAGS) -o $@ Lab2_ej1.c heat.c -lm
Lab2_ej1_double: Lab2_ej1.c heat.c heat.h crono.h
	$(CC) $(CFLAGS) -DUSA_DOUBLE -o $@ Lab2_ej1.c heat.c -lm
Lab2_omp: Lab2_omp.c heat.c heat.h
	$(CC) $(CFLAGS) -fopenmp -o $@ Lab2_omp.c heat.c -lm
Lab2_omp_double: Lab2_omp.c heat.c heat.h
	$(CC) $(CFLAGS) -fopenmp -DUSA_DOUBLE -o $@ Lab2_omp.c heat.c -lm
Lab2_ej3: Lab2_ej3.c heat.c heat.h
	$(MPICC) $(CFLAGS) -o $@ Lab2_ej3.c heat.c -lm
heat_cuda.o: heat.c heat.h
	$(CC) $(CFLAGS) -c heat.c -o $@
Lab2_ej4: Lab2_ej4.cu heat_cuda.o heat.h
	$(NVCC) $(NVFLAGS) -o $@ Lab2_ej4.cu heat_cuda.o -lm
Lab2_ej4_rapido: Lab2_ej4.cu heat_cuda.o heat.h
	$(NVCC) $(NVFLAGS) -DCUDA_EXPF_RAPIDA -o $@ Lab2_ej4.cu heat_cuda.o -lm
Lab2_ej5_techo: Lab2_ej5_techo.c
	$(CC) $(CFLAGS) -fopenmp -o $@ $<
Lab2_techo_cpu: Lab2_techo_cpu.c heat.h
	$(CC) $(CFLAGS) -fopenmp -o $@ $< -lm
Lab2_stream_cpu: Lab2_stream_cpu.c
	$(CC) $(CFLAGS) -fopenmp -o $@ $<
Lab2_techo_gpu: Lab2_techo_gpu.cu
	$(NVCC) $(NVFLAGS) -o $@ $<
Lab2_stream_gpu: Lab2_stream_gpu.cu
	$(NVCC) $(NVFLAGS) -o $@ $<

.PHONY: all
