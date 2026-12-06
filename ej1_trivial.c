/* ej1_trivial.c - malla 8x8, 1 iteracion, modo 0: programa frente a mano */
#include "heat.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define N 8

int main(void) {
  /* RELLENA tu cuenta en papel ANTES de ejecutar (-1 = sin calcular) */
  const struct { int i, j; double a_mano; } c[3] = {
      {1, 1, -1}, /* interior, pegada al borde caliente y al izquierdo */
      {1, 4, -1}, /* interior, pegada solo al borde caliente */
      {4, 4, -1}, /* centro */
  };

  real *u = malloc(sizeof(real) * N * N), *v = malloc(sizeof(real) * N * N);
  if (!u || !v) { fprintf(stderr, "sin memoria\n"); return 1; }

  real *r = jacobi_seq(u, v, N, 1, 0);
  if (!r) { fprintf(stderr, "jacobi_seq esta sin terminar\n"); return 1; }

  for (int i = 0; i < N; i++, puts(""))
    for (int j = 0; j < N; j++) printf("%8.3f", (double)r[i * N + j]);

  int ok = 1;
  puts("\ncasilla   a mano   programa");
  for (int k = 0; k < 3; k++) {
    double p = r[c[k].i * N + c[k].j];
    int bien = fabs(p - c[k].a_mano) <= 1e-3;
    printf("(%d,%d)  %8.3f   %8.3f   %s\n", c[k].i, c[k].j, c[k].a_mano, p,
           bien ? "OK" : "NO COINCIDE");
    ok &= bien;
  }
  free(u); free(v);
  return !ok;
}
