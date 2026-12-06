#include "termo.h"
#include <float.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>

static void paso_par(const double *u, double *un, int N) {
#pragma omp parallel for default(none) shared(u, un, N) schedule(static)
  for (int i = 1; i < N - 1; i++)
    for (int j = 1; j < N - 1; j++)
      un[IDX(i, j, N)] = celda(u, IDX(i, j, N), N);
}

static double residuo_par(const double *u, const double *un, int N) {
  double r = 00.0, d;
#pragma omp parallel for default(none) private(d) shared(u, un, N)             \
    reduction(max : r) schedule(static)
  for (int i = 1; i < N - 1; i++)
    for (int j = 1; j < N - 1; j++) {
      d = fabs(un[IDX(i, j, N)] - u[IDX(i, j, N)]);
      if (d > r)
        r = d;
    }
  return r;
}

/* Fallo deliberado: un único buffer, los vecinos ya se han actualizado en
   este paso. Tiene carreras de datos: solo sirve como contraejemplo. */
static void in_situ(Malla *m, int pasos) {
  double *u = m->u;
  int N = m->n;
  for (int t = 0; t < pasos; t++) {
#pragma omp parallel for default(none) shared(u, N) schedule(static)
    for (int i = 1; i < N - 1; i++)
      for (int j = 1; j < N - 1; j++)
        u[IDX(i, j, N)] = celda(u, IDX(i, j, N), N);
  }
}

/* Uso: ejercicio2 [N pasos] */
int main(int argc, char **argv) {
  if (argc > 3)
    error("Uso: ejercicio2 [N pasos]");
  int N = argc > 1 ? entero(argv[1], 3) : 2048,
      pasos = argc > 2 ? entero(argv[2], 1) : 300;

  Malla ref = reserva(N), m = reserva(N);
  /* Variable temporal para el swap */
  double *tmp;

  /* Referencia secuencial */
  inicializa(&ref);
  for (int k = 0; k < pasos; k++) {
    paso_jacobi(ref.u, ref.v, N);
    tmp = ref.u;
    ref.u = ref.v;
    ref.v = tmp;
  }

  /* Hilos */
  omp_set_dynamic(0); // Para que no me de menos hilos
  omp_set_schedule(omp_sched_static, 0);

  puts("variante,hilos,reales,dmax,dchecksum_rel,checksum,aceptado");
  for (int h = 0; h < 8; h++) {
    int hilos = HILOS[h], reales = 0;
    omp_set_num_threads(hilos);
#pragma omp parallel default(none) shared(reales)
    {
#pragma omp single
      reales = omp_get_num_threads();
    }

    /* Jacobi paralelo (doble buffer): tiene que coincidir con la referencia */
    inicializa(&m);
    double r, rprev = DBL_MAX, dmax, dchk;
    int monotono = 1;
    for (int k = 0; k < pasos; k++) {
      paso_par(m.u, m.v, N);
      r = residuo_par(m.u, m.v, N);
      tmp = m.u;
      m.u = m.v;
      m.v = tmp;
      if (r > rprev + 1e-12)
        monotono = 0;
      rprev = r;
    }
    int pasa = verifica(&m, &ref, &dmax, &dchk) && reales == hilos &&
               monotono && fisica(&m);
    printf("jacobi,%d,%d,%.17g,%.17g,%.17g,%d\n", hilos, reales, dmax, dchk,
           checksum(&m), pasa);
    if (!pasa)
      error("Jacobi no pasa la verificacion");

    /* In situ (INCORRECTO): contraejemplo */
    inicializa(&m);
    in_situ(&m, pasos);
    pasa = verifica(&m, &ref, &dmax, &dchk);
    printf("in_situ_INCORRECTO,%d,%d,%.17g,%.17g,%.17g,%d\n", hilos, reales,
           dmax, dchk, checksum(&m), pasa);
  }

  libera(&ref);
  libera(&m);
  return 0;
}
