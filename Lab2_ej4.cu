/* Lab2_ej4.cu - version CUDA: una hebra por casilla, plantilla de cinco
   puntos con los dos modos, las T iteraciones ENTERAS en la GPU
   (intercambiando punteros de dispositivo entre lanzamientos, sin bajar la
   malla al anfitrion hasta el final). Reutiliza heat_init_fila y la firma de
   heat.c (compilado como C, enlazado con extern "C") para que el estado
   inicial y la comprobacion sean IDENTICOS a las demas versiones.

   Uso:  ./Lab2_ej4 N pasos modo bx by [repeticiones] [fichero_campo]
   bx,by = dimensiones del bloque (p.ej. 32 8, 16 16, 8 32).

   Se cronometra con eventos de CUDA y POR SEPARADO: subida (H2D), calculo
   (los `pasos` kernels) y bajada (D2H), tal y como pide el apartado V.B.
   Cada repeticion vuelve a inicializar la malla en el anfitrion y la sube de
   nuevo: si se repitiera sobre el array ya evolucionado, la segunda
   repeticion arrancaria donde acabo la primera y se mediria el doble de
   iteraciones sin darse cuenta (la trampa del arnes que miente, apartado V.B).

   Honestidad del kernel (apartado 8.1.4 / Ejercicio 4 RAZ): por defecto se usa
   expf/exp, la MISMA funcion de biblioteca que usan las versiones de CPU
   (precision correcta, no la intrinseca rapida). Compilando con
   -DCUDA_EXPF_RAPIDA se cambia a __expf(), el intrinseco de hardware: mas
   rapido pero con un error relativo mucho mayor (no esta correctamente
   redondeado). Comparar las dos es precisamente lo que pide el RAZ.

   Compilacion:
     nvcc -O3 -o Lab2_ej4 Lab2_ej4.cu heat.c -lm
     nvcc -O3 -DUSA_DOUBLE -o Lab2_ej4_double Lab2_ej4.cu heat.c -lm
     nvcc -O3 -DCUDA_EXPF_RAPIDA -o Lab2_ej4_rapido Lab2_ej4.cu heat.c -lm

   Si el gcc por defecto del sistema es mas nuevo que el que soporta nvcc
   (aqui, nvcc 12.6 rechaza gcc 15), hay que fijar el compilador anfitrion:
     nvcc -O3 -ccbin g++-13 -o Lab2_ej4 Lab2_ej4.cu heat.c -lm              */
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

extern "C"
{
#include "heat.h"
}

#ifdef USA_DOUBLE
#define PRECISION "double"
#else
#define PRECISION "float"
#endif

#ifdef USA_DOUBLE
#define DEXP exp
#else
#ifdef CUDA_EXPF_RAPIDA
#define DEXP __expf
#else
#define DEXP expf
#endif
#endif

#define CUDA_CHECK(x)                                                        \
  do                                                                         \
  {                                                                          \
    cudaError_t _e = (x);                                                   \
    if (_e != cudaSuccess)                                                  \
    {                                                                       \
      fprintf(stderr, "error CUDA en %s:%d: %s\n", __FILE__, __LINE__,      \
              cudaGetErrorString(_e));                                      \
      exit(1);                                                              \
    }                                                                       \
  } while (0)

__device__ static real conductividad_dev(real t)
{
  return DEXP(-ARR_BETA * (t - T_AMBIENTE));
}

/* Una hebra por casilla. Las hebras que caen en el borde (i o j extremos)
   no hacen nada: el borde ya quedo fijado al inicializar las dos mallas en
   el anfitrion, y como nunca se escribe, se mantiene igual en ambas pase lo
   que pase con el intercambio de punteros. */
__global__ void kernel_paso(const real *in, real *out, int N, int modo)
{
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  int i = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= N || j >= N || i == 0 || i == N - 1 || j == 0 || j == N - 1)
  {
    return;
  }

  size_t idx = (size_t)i * N + j;
  if (modo == 0)
  {
    out[idx] = (real)0.25 * (in[idx - N] + in[idx + N] + in[idx - 1] + in[idx + 1]);
  }
  else
  {
    real ta = in[idx - N], tb = in[idx + N], ti = in[idx - 1], td = in[idx + 1];
    real ka = conductividad_dev(ta), kb = conductividad_dev(tb);
    real ki = conductividad_dev(ti), kd = conductividad_dev(td);
    real num = ka * ta + kb * tb + ki * ti + kd * td;
    real den = ka + kb + ki + kd;
    out[idx] = num / den;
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
  if (argc < 6)
  {
    fprintf(stderr,
            "uso: %s N pasos modo bx by [repeticiones] [fichero_campo]\n",
            argv[0]);
    return 1;
  }

  int N = atoi(argv[1]);
  int pasos = atoi(argv[2]);
  int modo = atoi(argv[3]);
  int bx = atoi(argv[4]);
  int by = atoi(argv[5]);
  int reps = 5;
  if (argc > 6)
  {
    reps = atoi(argv[6]);
  }
  const char *fichero = NULL;
  if (argc > 7)
  {
    fichero = argv[7];
  }

  if (N < 3 || pasos < 0 || (modo != 0 && modo != 1) || bx < 1 || by < 1 || reps < 1)
  {
    fprintf(stderr, "parametros no validos\n");
    return 1;
  }

  size_t n = (size_t)N * N;
  size_t bytes = n * sizeof(real);

  real *h_u = (real *)malloc(bytes);
  real *h_v = (real *)malloc(bytes);
  if (!h_u || !h_v)
  {
    fprintf(stderr, "sin memoria en el anfitrion\n");
    return 1;
  }

  real *d_u, *d_v;
  CUDA_CHECK(cudaMalloc(&d_u, bytes));
  CUDA_CHECK(cudaMalloc(&d_v, bytes));

  dim3 bloque((unsigned)bx, (unsigned)by);
  dim3 rejilla((unsigned)((N + bx - 1) / bx), (unsigned)((N + by - 1) / by));

  cudaEvent_t e_ini, e_subida, e_kernel, e_bajada;
  CUDA_CHECK(cudaEventCreate(&e_ini));
  CUDA_CHECK(cudaEventCreate(&e_subida));
  CUDA_CHECK(cudaEventCreate(&e_kernel));
  CUDA_CHECK(cudaEventCreate(&e_bajada));

  double *t_total = (double *)malloc((size_t)reps * sizeof(double));
  double *t_subida = (double *)malloc((size_t)reps * sizeof(double));
  double *t_kernel = (double *)malloc((size_t)reps * sizeof(double));
  double *t_bajada = (double *)malloc((size_t)reps * sizeof(double));
  if (!t_total || !t_subida || !t_kernel || !t_bajada)
  {
    fprintf(stderr, "sin memoria para los tiempos\n");
    return 1;
  }

  /* Una repeticion completa: reinicia el anfitrion, sube, hace los `pasos`
     kernels enteros en la GPU y baja. Se usa para el calentamiento y para
     cada repeticion medida, exactamente igual (misma condicion inicial). */
  auto una_repeticion = [&](float *ms_subida, float *ms_kernel, float *ms_bajada) {
    for (int i = 0; i < N; i++)
    {
      heat_init_fila(h_u + (size_t)i * N, N, i);
      heat_init_fila(h_v + (size_t)i * N, N, i);
    }

    CUDA_CHECK(cudaEventRecord(e_ini));
    CUDA_CHECK(cudaMemcpy(d_u, h_u, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(e_subida));

    real *in = d_u, *out = d_v;
    for (int t = 0; t < pasos; t++)
    {
      kernel_paso<<<rejilla, bloque>>>(in, out, N, modo);
      CUDA_CHECK(cudaGetLastError());
      real *tmp = in;
      in = out;
      out = tmp;
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e_kernel));

    CUDA_CHECK(cudaMemcpy(h_u, in, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e_bajada));
    CUDA_CHECK(cudaEventSynchronize(e_bajada));

    CUDA_CHECK(cudaEventElapsedTime(ms_subida, e_ini, e_subida));
    CUDA_CHECK(cudaEventElapsedTime(ms_kernel, e_subida, e_kernel));
    CUDA_CHECK(cudaEventElapsedTime(ms_bajada, e_kernel, e_bajada));
  };

  float ms_s, ms_k, ms_b;
  una_repeticion(&ms_s, &ms_k, &ms_b); /* calentamiento, no se mide */

  for (int k = 0; k < reps; k++)
  {
    una_repeticion(&ms_s, &ms_k, &ms_b);
    t_subida[k] = ms_s;
    t_kernel[k] = ms_k;
    t_bajada[k] = ms_b;
    t_total[k] = (double)(ms_s + ms_k + ms_b) / 1000.0; /* segundos, como las demas versiones */
  }

  double tot_min = t_total[0], tot_max = t_total[0];
  for (int k = 1; k < reps; k++)
  {
    if (t_total[k] < tot_min) tot_min = t_total[k];
    if (t_total[k] > tot_max) tot_max = t_total[k];
  }
  /* Se seleccionan las fases de LA MISMA repeticion mediana del total. */
  double *ordenados = (double *)malloc((size_t)reps * sizeof(double));
  if (!ordenados) { fprintf(stderr, "sin memoria\n"); return 1; }
  for (int k = 0; k < reps; k++) ordenados[k] = t_total[k];
  qsort(ordenados, (size_t)reps, sizeof(double), compara);
  double tot_med = ordenados[reps / 2];
  int elegida = 0;
  while (t_total[elegida] != tot_med) elegida++;
  double sub_med = t_subida[elegida];
  double ker_med = t_kernel[elegida];
  double baj_med = t_bajada[elegida];
  free(ordenados);
  double pct_transf = 100.0 * (sub_med + baj_med) / (sub_med + ker_med + baj_med);

  firma_t f;
  firma_inicia(&f);
  firma_acumula(&f, h_u, n);

  /* version,precision,N,pasos,modo,hilos_bloque,reps,t_min,t_mediana,t_max,
     suma,norma2,maxabs,bx,by,subida_ms,kernel_ms,bajada_ms,pct_transferencia */
  printf("cuda,%s,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.12e,%.12e,%.6f,%d,%d,%.4f,%.4f,%.4f,%.2f\n",
         PRECISION, N, pasos, modo, bx * by, reps, tot_min, tot_med, tot_max,
         f.suma, f.norma2, f.maxabs, bx, by, sub_med, ker_med, baj_med, pct_transf);

  if (fichero)
  {
    FILE *fp = fopen(fichero, "wb");
    if (!fp || fwrite(h_u, sizeof(real), n, fp) != n)
    {
      fprintf(stderr, "no se ha podido guardar %s\n", fichero);
      return 1;
    }
    fclose(fp);
  }

  free(h_u);
  free(h_v);
  free(t_total);
  free(t_subida);
  free(t_kernel);
  free(t_bajada);
  CUDA_CHECK(cudaFree(d_u));
  CUDA_CHECK(cudaFree(d_v));
  CUDA_CHECK(cudaEventDestroy(e_ini));
  CUDA_CHECK(cudaEventDestroy(e_subida));
  CUDA_CHECK(cudaEventDestroy(e_kernel));
  CUDA_CHECK(cudaEventDestroy(e_bajada));
  return 0;
}
