/* Lab2_ej1.c - la referencia secuencial: mide jacobi_seq y firma el resultado.

   Uso:   ./Lab2_ej1 N pasos modo [repeticiones] [fichero_campo]

   Se hace una ejecucion de calentamiento que no se mide y despues
   `repeticiones` ejecuciones medidas (5 por defecto). Cada ejecucion arranca
   de la condicion inicial, porque jacobi_seq inicializa las dos mallas.
   Imprime una linea CSV con el minimo, la mediana y el maximo del tiempo y
   la firma del campo final. Si se da fichero_campo, guarda ahi el campo final
   en binario, para compararlo casilla a casilla con las otras versiones.

   Compilacion:
     gcc -O3 -march=native -Wall -Wextra -o Lab2_ej1 Lab2_ej1.c heat.c -lm
     gcc -O3 -march=native -Wall -Wextra -DUSA_DOUBLE -o Lab2_ej1_double \
         Lab2_ej1.c heat.c -lm                                              */
#define _POSIX_C_SOURCE 199309L
#include "crono.h"
#include "heat.h"
#include <stdio.h>
#include <stdlib.h>

#ifdef USA_DOUBLE
#define PRECISION "double"
#else
#define PRECISION "float"
#endif

/* Para ordenar los tiempos y sacar la mediana */
static int compara(const void *a, const void *b)
{
  double x = *(const double *)a;
  double y = *(const double *)b;
  return (x > y) - (x < y);
}

int main(int argc, char **argv)
{
  if (argc < 4)
  {
    fprintf(stderr, "uso: %s N pasos modo [repeticiones] [fichero_campo]\n", argv[0]);
    return 1;
  }

  int N = atoi(argv[1]);
  int pasos = atoi(argv[2]);
  int modo = atoi(argv[3]);
  int reps = 5;
  if (argc > 4)
  {
    reps = atoi(argv[4]);
  }
  const char *fichero = NULL;
  if (argc > 5)
  {
    fichero = argv[5];
  }

  if (N < 3 || pasos < 0 || (modo != 0 && modo != 1) || reps < 1)
  {
    fprintf(stderr, "parametros no validos\n");
    return 1;
  }

  size_t n = (size_t)N * N;
  real *u = malloc(n * sizeof(real));
  real *v = malloc(n * sizeof(real));
  double *t = malloc((size_t)reps * sizeof(double));
  if (!u || !v || !t)
  {
    fprintf(stderr, "sin memoria\n");
    return 1;
  }

  /* Calentamiento: la primera vez el sistema reserva de verdad las paginas
     de memoria, y eso no es tiempo del calculo */
  real *r = jacobi_seq(u, v, N, pasos, modo);

  for (int k = 0; k < reps; k++)
  {
    double t0 = reloj();
    r = jacobi_seq(u, v, N, pasos, modo);
    t[k] = reloj() - t0;
  }
  qsort(t, (size_t)reps, sizeof(double), compara);

  firma_t f;
  firma_inicia(&f);
  firma_acumula(&f, r, n);

  /* version,precision,N,pasos,modo,trabajadores,reps,t_min,t_mediana,t_max,
     suma,norma2,maxabs */
  printf("sec,%s,%d,%d,%d,1,%d,%.6f,%.6f,%.6f,%.12e,%.12e,%.6f\n",
         PRECISION, N, pasos, modo, reps, t[0], t[reps / 2], t[reps - 1],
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