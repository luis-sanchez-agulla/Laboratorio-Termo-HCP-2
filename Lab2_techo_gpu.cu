/* Lab2_techo_gpu.cu - techo de calculo de la GPU para el Ejercicio 6: un
   kernel donde cada hebra solo hace aritmetica sobre registros (CADENAS
   acumuladores independientes, igual que Lab2_techo_cpu.c), sin tocar
   memoria global dentro del bucle. La rejilla se elige grande para saturar
   la GPU; el techo es el MAYOR GFLOP/s que se mida al barrer configuraciones
   (apartado V.B / Ejercicio 6).

   Uso:  ./Lab2_techo_gpu hilos_por_bloque bloques [iteraciones]

   Compilacion:  nvcc -O3 -o Lab2_techo_gpu Lab2_techo_gpu.cu           */
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define CADENAS 8

#define CUDA_CHECK(x)                                                        \
  do                                                                         \
  {                                                                          \
    cudaError_t _e = (x);                                                    \
    if (_e != cudaSuccess)                                                   \
    {                                                                        \
      fprintf(stderr, "error CUDA en %s:%d: %s\n", __FILE__, __LINE__,       \
              cudaGetErrorString(_e));                                       \
      exit(1);                                                               \
    }                                                                        \
  } while (0)

/* Cada hebra guarda su resultado en salida[idx]: obliga al compilador a
   conservarlo, que si no el bucle seria codigo muerto. */
__global__ void kernel_techo(long iters, float *salida)
{
  float a[CADENAS];
  #pragma unroll
  for (int c = 0; c < CADENAS; c++)
  {
    a[c] = 1.0f + 0.000001f * (float)(c + 1);
  }

  for (long i = 0; i < iters; i++)
  {
    #pragma unroll
    for (int c = 0; c < CADENAS; c++)
    {
      a[c] = a[c] * 1.0000001f + 0.0000001f;
    }
  }

  float s = 0.0f;
  #pragma unroll
  for (int c = 0; c < CADENAS; c++)
  {
    s += a[c];
  }

  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  salida[idx] = s;
}

int main(int argc, char **argv)
{
  if (argc < 3)
  {
    fprintf(stderr, "uso: %s hilos_por_bloque bloques [iteraciones]\n", argv[0]);
    return 1;
  }

  int hpb = atoi(argv[1]);
  int bloques = atoi(argv[2]);
  long iters = 200000000L;
  if (argc > 3)
  {
    iters = atol(argv[3]);
  }
  if (hpb < 1 || bloques < 1 || iters < 1)
  {
    fprintf(stderr, "parametros no validos\n");
    return 1;
  }

  long total_hilos = (long)hpb * bloques;
  float *d_salida;
  CUDA_CHECK(cudaMalloc(&d_salida, (size_t)total_hilos * sizeof(float)));

  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));

  /* calentamiento: deja el reloj de la GPU en su frecuencia de crucero */
  kernel_techo<<<bloques, hpb>>>(iters, d_salida);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaEventRecord(e0));
  kernel_techo<<<bloques, hpb>>>(iters, d_salida);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(e1));
  CUDA_CHECK(cudaEventSynchronize(e1));

  float ms;
  CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  double t = (double)ms / 1000.0;

  double flops_por_hilo = (double)iters * CADENAS * 2.0; /* mult + add */
  double gflops = flops_por_hilo * (double)total_hilos / t / 1e9;

  /* hilos_por_bloque,bloques,total_hilos,segundos,gflops */
  printf("techo_gpu,%d,%d,%ld,%.6f,%.3f\n", hpb, bloques, total_hilos, t, gflops);

  cudaFree(d_salida);
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  return 0;
}
