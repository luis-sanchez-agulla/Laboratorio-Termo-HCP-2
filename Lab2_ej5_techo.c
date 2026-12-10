/* Lab2_ej5_techo.c - el techo real de la maquina (Ejercicio 5, [MED]).

   Un bucle que solo hace aritmetica sobre registros: sin tocar memoria y sin
   sincronizar. Se reparte un trabajo TOTAL fijo entre `hilos` hilos (como en
   la escalabilidad fuerte), asi que su speedup es lo mejor que el hardware
   puede dar: lo que quede por debajo de esa curva ya no lo pone la maquina,
   lo pone el programa.

   Cada hilo lleva CADENAS = 64 acumuladores independientes para que la
   latencia de la multiplicacion-suma no frene al procesador: el compilador
   los agrupa de 8 en 8 en registros AVX, asi que son 8 cadenas vectoriales,
   las que hacen falta para llenar las dos unidades de FMA (4 ciclos de
   latencia x 2 unidades). Con menos cadenas se mediria la latencia y no el
   techo de calculo. Es el mismo bucle que Lab2_techo_cpu.c, asi que el
   GFLOP/s que da con todos los hilos es tambien el techo de calculo del
   roofline (Ejercicio 6).

   Los acumuladores se suman al final en `sumidero` y se imprimen: si no, el
   compilador podria eliminar todo el bucle y se mediria un cero.

   Uso:   ./Lab2_ej5_techo trabajo hilos [repeticiones]
          trabajo = iteraciones TOTALES del bucle (se reparten entre hilos).

   Salida CSV: techo,float,trabajo,hilos,reps,t_min,t_mediana,t_max,gflops,sumidero
   (gflops con la mediana: 2 x CADENAS operaciones en coma flotante por
   iteracion, una multiplicacion y una suma por acumulador)

   Compilacion:
     gcc -O3 -march=native -fopenmp -Wall -Wextra -o Lab2_ej5_techo Lab2_ej5_techo.c */
#define _POSIX_C_SOURCE 199309L
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#define CADENAS 64 /* acumuladores independientes por hilo (8 registros AVX) */

static int compara(const void *a, const void *b)
{
  double x = *(const double *)a;
  double y = *(const double *)b;
  return (x > y) - (x < y);
}

/* Una ejecucion medida. El cronometro va FUERA de la region paralela. */
static double una_vez(long iters_por_hilo, int hilos, float c, float d,
                      double *sumidero, int *reales)
{
  double suma = 0.0;
  double t0 = omp_get_wtime();
  #pragma omp parallel num_threads(hilos) reduction(+ : suma)
  {
    #pragma omp single
    {
      *reales = omp_get_num_threads();
    }
    float a[CADENAS];
    for (int k = 0; k < CADENAS; k++)
    {
      a[k] = 1.0f + (float)k;
    }
    for (long i = 0; i < iters_por_hilo; i++)
    {
      for (int k = 0; k < CADENAS; k++)
      {
        a[k] = a[k] * c + d;
      }
    }
    for (int k = 0; k < CADENAS; k++)
    {
      suma += (double)a[k];
    }
  }
  double dt = omp_get_wtime() - t0;
  *sumidero = suma;
  return dt;
}

int main(int argc, char **argv)
{
  if (argc < 3)
  {
    fprintf(stderr, "uso: %s trabajo hilos [repeticiones]\n", argv[0]);
    return 1;
  }

  long trabajo = atol(argv[1]);
  int hilos = atoi(argv[2]);
  int reps = 5;
  if (argc > 3)
  {
    reps = atoi(argv[3]);
  }
  if (trabajo < 1 || hilos < 1 || reps < 1)
  {
    fprintf(stderr, "parametros no validos\n");
    return 1;
  }

  omp_set_dynamic(0);

  /* Constantes leidas de una variable volatile: el compilador no puede
     convertir el bucle en una cuenta cerrada. */
  volatile float c_v = 0.999999f, d_v = 1e-6f;
  float c = c_v;
  float d = d_v;

  long iters_por_hilo = trabajo / hilos;
  double *t = malloc((size_t)reps * sizeof(double));
  if (!t)
  {
    fprintf(stderr, "sin memoria\n");
    return 1;
  }

  double sumidero = 0.0;
  int reales = 0;
  una_vez(iters_por_hilo, hilos, c, d, &sumidero, &reales); /* calentamiento */

  for (int k = 0; k < reps; k++)
  {
    t[k] = una_vez(iters_por_hilo, hilos, c, d, &sumidero, &reales);
  }
  qsort(t, (size_t)reps, sizeof(double), compara);

  if (reales != hilos)
  {
    fprintf(stderr, "aviso: se pidieron %d hilos y la region uso %d\n", hilos, reales);
  }

  double gflops = 2.0 * CADENAS * (double)(iters_por_hilo * reales) / t[reps / 2] / 1e9;
  printf("techo,float,%ld,%d,%d,%.6f,%.6f,%.6f,%.3f,%.6e\n",
         iters_por_hilo * reales, reales, reps, t[0], t[reps / 2], t[reps - 1],
         gflops, sumidero);

  free(t);
  return 0;
}
