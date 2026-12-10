/* Lab2_techo_cpu.c - techo de calculo del procesador para el Ejercicio 6:
   un bucle corto que solo hace aritmetica sobre registros (CADENAS
   acumuladores independientes por hilo, para dar paralelismo a nivel de
   instruccion sin tocar memoria), sin sincronizar dentro del bucle medido,
   escalado de 1 a `hilos` trabajadores.

   Por que 64 cadenas y no 8: con -O3 -march=native el compilador mete 8
   floats en UN registro AVX de 256 bits, asi que 8 acumuladores son una sola
   cadena de FMA, y cada FMA tiene que esperar a que acabe el anterior (unos
   4 ciclos de latencia). Eso mide la LATENCIA del FMA, no su rendimiento.
   Para llenar las dos unidades de FMA de un nucleo hacen falta al menos
   latencia x unidades = 4 x 2 = 8 cadenas vectoriales independientes, es
   decir, 64 floats. Medido en la preparacion: con un hilo, 8 cadenas dan
   ~10 GFLOP/s y 64 cadenas ~87 GFLOP/s.

   Uso:   ./Lab2_techo_cpu hilos [iteraciones]

   Imprime una linea CSV con los GFLOP/s sostenidos. El techo de la maquina
   es el MAYOR de los que se midan al barrer hilos de 1 al numero logico de
   procesadores (apartado V.F / Ejercicio 6).

   Compilacion:
     gcc -O3 -march=native -fopenmp -Wall -Wextra -o Lab2_techo_cpu Lab2_techo_cpu.c -lm */
#include "heat.h"
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#define CADENAS 64 /* acumuladores independientes por hilo (8 registros AVX) */

int main(int argc, char **argv)
{
  if (argc < 2)
  {
    fprintf(stderr, "uso: %s hilos [iteraciones]\n", argv[0]);
    return 1;
  }

  int hilos = atoi(argv[1]);
  long iters = 2000000000L;
  if (argc > 2)
  {
    iters = atol(argv[2]);
  }
  if (hilos < 1 || iters < 1)
  {
    fprintf(stderr, "parametros no validos\n");
    return 1;
  }

  omp_set_dynamic(0);
  omp_set_num_threads(hilos);

  /* Un acumulador final por hilo: obliga al compilador a conservar el
     resultado del bucle, que si no seria codigo muerto y lo eliminaria. */
  double *parcial = calloc((size_t)hilos, sizeof(double));
  if (!parcial)
  {
    fprintf(stderr, "sin memoria\n");
    return 1;
  }

  double t0 = omp_get_wtime();
  #pragma omp parallel
  {
    int id = omp_get_thread_num();
    real a[CADENAS];
    for (int c = 0; c < CADENAS; c++)
    {
      a[c] = (real)(1.0 + 0.000001 * (c + 1));
    }

    for (long i = 0; i < iters; i++)
    {
      for (int c = 0; c < CADENAS; c++)
      {
        /* 1 multiplicacion + 1 suma por acumulador y paso: ni lee ni
           escribe memoria, solo registros. */
        a[c] = a[c] * (real)1.0000001 + (real)0.0000001;
      }
    }

    double s = 0.0;
    for (int c = 0; c < CADENAS; c++)
    {
      s += (double)a[c];
    }
    parcial[id] = s;
  }
  double t = omp_get_wtime() - t0;

  double suma = 0.0;
  for (int k = 0; k < hilos; k++)
  {
    suma += parcial[k];
  }

  double flops_por_hilo = (double)iters * CADENAS * 2.0; /* mult + add */
  double gflops = flops_por_hilo * hilos / t / 1e9;

  /* hilos,segundos,gflops,suma_de_control */
  printf("techo_cpu,%d,%.6f,%.3f,%.6e\n", hilos, t, gflops, suma);

  free(parcial);
  return 0;
}
