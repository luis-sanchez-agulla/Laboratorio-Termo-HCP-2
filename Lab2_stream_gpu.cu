/* Lab2_stream_gpu.cu - techo de MEMORIA de la GPU (Ejercicio 6): la misma
   triada que Lab2_stream_cpu.c, a[i] = b[i] + s * c[i], con una hebra por
   elemento, sobre vectores que ya estan en la memoria de la GPU (no se
   cronometra ninguna transferencia: se mide la memoria de la GPU, no el bus).

   Igual que en la CPU, es un programa independiente del Jacobi: el ancho de
   banda que se deduzca del kernel de Lab2_ej4 tiene que quedar por debajo
   de este techo.

   Por defecto 64 M floats por vector (768 MB en total), mucho mas que la
   cache L2 de la GPU. Bytes por elemento: 12 (lee b y c, escribe a); en la
   GPU no hay lectura previa de la linea al escribir.

   Uso:   ./Lab2_stream_gpu [elementos] [hilos_por_bloque] [repeticiones]

   Salida CSV: stream_gpu,float,elementos,hilos_por_bloque,reps,t_min,
               t_mediana,gbs_max,gbs_mediana

   Compilacion:
     nvcc -O3 -o Lab2_stream_gpu Lab2_stream_gpu.cu
     (si nvcc no acepta el gcc del sistema: nvcc -O3 -ccbin g++-13 ...)    */
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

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

__global__ void triada(float *a, const float *b, const float *c, float s, long n)
{
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
  {
    a[i] = b[i] + s * c[i];
  }
}

__global__ void rellena(float *v, float valor, long n)
{
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
  {
    v[i] = valor;
  }
}

static int compara(const void *a, const void *b)
{
  double x = *(const double *)a;
  double y = *(const double *)b;
  return (x > y) - (x < y);
}

int main(int argc, char **argv)
{
  long n = 64L * 1024 * 1024;
  int hpb = 256;
  int reps = 20;
  if (argc > 1)
  {
    n = atol(argv[1]);
  }
  if (argc > 2)
  {
    hpb = atoi(argv[2]);
  }
  if (argc > 3)
  {
    reps = atoi(argv[3]);
  }
  if (n < 1 || hpb < 1 || reps < 1)
  {
    fprintf(stderr, "parametros no validos\n");
    return 1;
  }

  size_t bytes = (size_t)n * sizeof(float);
  float *a, *b, *c;
  CUDA_CHECK(cudaMalloc(&a, bytes));
  CUDA_CHECK(cudaMalloc(&b, bytes));
  CUDA_CHECK(cudaMalloc(&c, bytes));

  unsigned bloques = (unsigned)((n + hpb - 1) / hpb);
  rellena<<<bloques, hpb>>>(a, 0.0f, n);
  rellena<<<bloques, hpb>>>(b, 1.0f, n);
  rellena<<<bloques, hpb>>>(c, 2.0f, n);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));

  double *t = (double *)malloc((size_t)reps * sizeof(double));
  if (!t)
  {
    fprintf(stderr, "sin memoria\n");
    return 1;
  }

  for (int k = -1; k < reps; k++) /* k = -1 es el calentamiento: no se mide */
  {
    CUDA_CHECK(cudaEventRecord(e0));
    triada<<<bloques, hpb>>>(a, b, c, 3.0f, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    if (k >= 0)
    {
      t[k] = (double)ms / 1000.0;
    }
  }
  qsort(t, (size_t)reps, sizeof(double), compara);

  /* Comprobacion: se baja un valor y se mira que la triada se ha hecho */
  float extremo;
  CUDA_CHECK(cudaMemcpy(&extremo, a + n - 1, sizeof(float), cudaMemcpyDeviceToHost));
  if (extremo != 7.0f)
  {
    fprintf(stderr, "la triada no ha dado el resultado esperado\n");
    return 1;
  }

  double gb = 12.0 * (double)n / 1e9;
  printf("stream_gpu,float,%ld,%d,%d,%.6f,%.6f,%.2f,%.2f\n", n, hpb, reps, t[0],
         t[reps / 2], gb / t[0], gb / t[reps / 2]);

  free(t);
  cudaFree(a);
  cudaFree(b);
  cudaFree(c);
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  return 0;
}
