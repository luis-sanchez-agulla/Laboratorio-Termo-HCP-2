/* Lab2_stream_cpu.c - techo de MEMORIA del procesador (Ejercicio 6): una
   triada al estilo STREAM, a[i] = b[i] + s * c[i], repartida con OpenMP.

   Es un programa INDEPENDIENTE del Jacobi a proposito: si el ancho de banda
   del techo se sacara de los tiempos del propio Jacobi, el punto del modo 0
   caeria sobre la rampa por construccion y la prediccion de la ventaja de la
   GPU no comprobaria nada. Con un techo medido aparte, el ancho de banda que
   se deduce del Jacobi tiene que quedar POR DEBAJO de este; si quedara por
   encima, hay un error en la cuenta de bytes o en esta medida.

   Los tres vectores juntos tienen que ocupar varias veces la cache L3 (24 MB
   en el i7-12650H) para medir la memoria y no la cache: por defecto son
   64 M floats cada uno, 768 MB en total.

   Bytes por elemento: 12 (lee b y c, escribe a), el convenio de STREAM. No
   cuenta la lectura previa de la linea de a que hace el procesador antes de
   escribirla (write-allocate); con ella serian 16. Se imprimen los dos.

   Uso:   ./Lab2_stream_cpu hilos [elementos] [repeticiones]

   Salida CSV: stream_cpu,float,elementos,hilos,reps,t_min,t_mediana,
               gbs_12B_max,gbs_12B_mediana,gbs_16B_max

   Compilacion:
     gcc -O3 -march=native -fopenmp -Wall -Wextra -o Lab2_stream_cpu Lab2_stream_cpu.c */
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

static int compara(const void *a, const void *b)
{
  double x = *(const double *)a;
  double y = *(const double *)b;
  return (x > y) - (x < y);
}

int main(int argc, char **argv)
{
  if (argc < 2)
  {
    fprintf(stderr, "uso: %s hilos [elementos] [repeticiones]\n", argv[0]);
    return 1;
  }

  int hilos = atoi(argv[1]);
  long n = 64L * 1024 * 1024;
  if (argc > 2)
  {
    n = atol(argv[2]);
  }
  int reps = 10;
  if (argc > 3)
  {
    reps = atoi(argv[3]);
  }
  if (hilos < 1 || n < 1 || reps < 1)
  {
    fprintf(stderr, "parametros no validos\n");
    return 1;
  }

  omp_set_dynamic(0);
  omp_set_num_threads(hilos);

  float *a = malloc((size_t)n * sizeof(float));
  float *b = malloc((size_t)n * sizeof(float));
  float *c = malloc((size_t)n * sizeof(float));
  double *t = malloc((size_t)reps * sizeof(double));
  if (!a || !b || !c || !t)
  {
    fprintf(stderr, "sin memoria\n");
    return 1;
  }

  /* Primer contacto en paralelo y con el mismo reparto que el bucle medido:
     cada hilo toca primero las paginas que luego va a usar. */
  #pragma omp parallel for schedule(static)
  for (long i = 0; i < n; i++)
  {
    a[i] = 0.0f;
    b[i] = 1.0f;
    c[i] = 2.0f;
  }

  const float s = 3.0f;
  for (int k = -1; k < reps; k++) /* k = -1 es el calentamiento: no se mide */
  {
    double t0 = omp_get_wtime();
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++)
    {
      a[i] = b[i] + s * c[i];
    }
    double dt = omp_get_wtime() - t0;
    if (k >= 0)
    {
      t[k] = dt;
    }
  }
  qsort(t, (size_t)reps, sizeof(double), compara);

  /* Comprobacion: si el bucle no se hubiera hecho, a valdria 0 */
  if (a[0] != 7.0f || a[n - 1] != 7.0f)
  {
    fprintf(stderr, "la triada no ha dado el resultado esperado\n");
    return 1;
  }

  double gb12 = 12.0 * (double)n / 1e9;
  double gb16 = 16.0 * (double)n / 1e9;
  printf("stream_cpu,float,%ld,%d,%d,%.6f,%.6f,%.2f,%.2f,%.2f\n", n, hilos, reps,
         t[0], t[reps / 2], gb12 / t[0], gb12 / t[reps / 2], gb16 / t[0]);

  free(a);
  free(b);
  free(c);
  free(t);
  return 0;
}
