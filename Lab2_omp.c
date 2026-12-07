/* Lab2_omp.c - version OpenMP: mismo heat_fila que la secuencial, reparto de
   filas con un solo #pragma omp parallel for. El bucle temporal NO se reparte
   (cada iteracion depende de la anterior), igual que en el Laboratorio 1.

   Uso:   ./Lab2_omp N pasos modo hilos [repeticiones] [fichero_campo]

   El cronometro va FUERA de la region paralela (omp_get_wtime), como pide el
   apartado V.F. Cada repeticion vuelve a partir de la condicion inicial,
   porque jacobi_omp inicializa las dos mallas en cada llamada.

   Compilacion:
     gcc -O3 -march=native -fopenmp -Wall -Wextra -o Lab2_omp Lab2_omp.c heat.c -lm
     gcc -O3 -march=native -fopenmp -Wall -Wextra -DUSA_DOUBLE -o Lab2_omp_double \
         Lab2_omp.c heat.c -lm                                                     */
#define _POSIX_C_SOURCE 199309L
#include "heat.h"
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef USA_DOUBLE
#define PRECISION "double"
#else
#define PRECISION "float"
#endif

/* Jacobi con OpenMP. hilos_reales recoge cuantos hilos ha visto realmente
   la region paralela (puede no coincidir con lo pedido si OMP_NUM_THREADS
   o el sistema limitan el numero). */
static real *jacobi_omp(real *u, real *v, int N, int pasos, int modo,
                         int *hilos_reales)
{
  #pragma omp parallel for schedule(static)
  for (int i = 0; i < N; i++)
  {
    heat_init_fila(u + (size_t)i * N, N, i);
    heat_init_fila(v + (size_t)i * N, N, i);
  }

  for (int t = 0; t < pasos; t++)
  {
    #pragma omp parallel for schedule(static)
    for (int i = 1; i < N - 1; i++)
    {
      if (i == 1)
      {
        *hilos_reales = omp_get_num_threads();
      }
      const real *cen = u + (size_t)i * N;
      heat_fila(v + (size_t)i * N, cen - N, cen, cen + N, N, modo);
    }

    real *tmp = u;
    u = v;
    v = tmp;
  }

  return u;
}

static int compara(const void *a, const void *b)
{
  double x = *(const double *)a;
  double y = *(const double *)b;
  return (x > y) - (x < y);
}

int main(int argc, char **argv)
{
  if (argc < 5)
  {
    fprintf(stderr, "uso: %s N pasos modo hilos [repeticiones] [fichero_campo]\n",
            argv[0]);
    return 1;
  }

  int N = atoi(argv[1]);
  int pasos = atoi(argv[2]);
  int modo = atoi(argv[3]);
  int hilos = atoi(argv[4]);
  int reps = 5;
  if (argc > 5)
  {
    reps = atoi(argv[5]);
  }
  const char *fichero = NULL;
  if (argc > 6)
  {
    fichero = argv[6];
  }

  if (N < 3 || pasos < 0 || (modo != 0 && modo != 1) || hilos < 1 || reps < 1)
  {
    fprintf(stderr, "parametros no validos\n");
    return 1;
  }

  omp_set_dynamic(0);
  omp_set_num_threads(hilos);

  size_t n = (size_t)N * N;
  real *u = malloc(n * sizeof(real));
  real *v = malloc(n * sizeof(real));
  double *t = malloc((size_t)reps * sizeof(double));
  if (!u || !v || !t)
  {
    fprintf(stderr, "sin memoria\n");
    return 1;
  }

  int reales = 0;
  /* Calentamiento: no se mide, pero deja las paginas ya reservadas */
  real *r = jacobi_omp(u, v, N, pasos, modo, &reales);

  for (int k = 0; k < reps; k++)
  {
    double t0 = omp_get_wtime();
    r = jacobi_omp(u, v, N, pasos, modo, &reales);
    t[k] = omp_get_wtime() - t0;
  }
  qsort(t, (size_t)reps, sizeof(double), compara);

  if (reales != hilos)
  {
    fprintf(stderr, "aviso: se pidieron %d hilos y la region uso %d\n", hilos, reales);
  }

  firma_t f;
  firma_inicia(&f);
  firma_acumula(&f, r, n);

  printf("omp,%s,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.12e,%.12e,%.6f\n",
         PRECISION, N, pasos, modo, reales, reps, t[0], t[reps / 2], t[reps - 1],
         f.suma, f.norma2, f.maxabs);

  if (fichero)
  {
    FILE *fp = fopen(fichero, "wb");
    if (!fp || fwrite(r, sizeof(real), n, fp) != n)
    {
      fprintf(stderr, "no se ha podido guardar %s\n", fichero);
      return 1;
    }
    fclose(fp);
  }

  free(u);
  free(v);
  free(t);
  return 0;
}
