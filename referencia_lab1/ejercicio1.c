#define _POSIX_C_SOURCE 199309L

#include "termo.h"
#include "crono.h"
#include <float.h>
#include <stdio.h>
#include <string.h>

/* Ejercicio 1: referencia secuencial (sin -fopenmp) para el speedup absoluto.
   Uso: ejercicio1 N pasos medida|simulacion tolerancia repeticiones */
int main(int argc, char **argv) {
  if (argc != 6) {
    fprintf(stderr,
            "Uso: %s N pasos medida|simulacion tolerancia repeticiones\n",
            argv[0]);
    return 1;
  }
  int N = entero(argv[1], 3), pasos = entero(argv[2], 1),
      reps = entero(argv[5], 1);
  double tol = real(argv[4]);

  // modo 0 = medida (pasos fijos), 1 = simulación (tolerancia)
  int modo = 0;
  if (!strcmp(argv[3], "simulacion")) {
    modo = 1;
    reps = 1; // la simulación se ejecuta una sola vez
  } else if (strcmp(argv[3], "medida"))
    error("modo desconocido");

  Malla m = reserva(N);
  double mejor = DBL_MAX, r = 0.0, rprev;
  int k = 0, monotono = 1;

  for (int rep = 0; rep < reps; rep++) {
    inicializa(&m); // dentro del bucle de reps, fuera del crono
    rprev = DBL_MAX;
    monotono = 1;
    double t0 = reloj();
    for (k = 0; k < pasos; k++) {
      paso_jacobi(m.u, m.v, N);
      r = residuo(m.u, m.v, N);
      // swap, de punteros
      double *tmp = m.u;
      m.u = m.v;
      m.v = tmp;
      if (r > rprev + 1e-12)
        monotono = 0;
      rprev = r;
      if (modo == 1 && r < tol) {
        k++;
        break;
      }
    }
    double dt = reloj() - t0;
    if (dt < mejor)
      mejor = dt;
  }

  // fuera del crono; checksum además evita que -O2 borre el cálculo
  double chk = checksum(&m);
  int ok = monotono && fisica(&m);

  printf("n,pasos,reps,criterio,segundos,residuo,checksum,fisica,convergido,"
         "ns_celda_paso\n");
  printf("%d,%d,%d,minimo,%.12g,%.17g,%.17g,%d,%d,%.9g\n", N, k, reps, mejor,
         r, chk, ok, r < tol, mejor * 1e9 / ((double)N * N * k));
  libera(&m);
  return !ok;
}
