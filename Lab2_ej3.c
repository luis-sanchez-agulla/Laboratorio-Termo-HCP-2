/* Lab2_ej3.c - version MPI: descomposicion de dominio 1D por bandas de filas,
   con dos filas fantasma por proceso (halo) y la MISMA heat_fila que las
   demas versiones. El reparto es equilibrado: si N no es multiplo de P, los
   primeros (N % P) procesos se llevan una fila mas, para que nadie quede muy
   por encima de los demas (Figura 2.3 / apartado V.A).

   Buffer local de cada proceso: (filas_propias + 2) filas de N columnas.
     fila 0            = halo de arriba  (copia del vecino, o sin uso en P0)
     filas 1..propias   = filas PROPIAS de este proceso
     fila propias+1     = halo de abajo  (copia del vecino, o sin uso en Pultimo)

   Los extremos (P0 no tiene vecino arriba, Pultimo no tiene vecino abajo) se
   resuelven con MPI_PROC_NULL: MPI_Sendrecv con ese "vecino" no hace nada, sin
   tener que llenar el codigo de condicionales (apartado V.A).

   La firma global se construye reduciendo las firmas LOCALES, y cada proceso
   firma unicamente sus filas propias (nunca los halos), para que ninguna fila
   de la frontera se cuente dos veces.

   Uso:  mpirun -np P ./Lab2_ej3 N pasos modo [repeticiones] [fichero_campo]

   Salida CSV: las 13 columnas comunes a todas las versiones y dos mas,
   frac_comunicacion (0 a 1) y t_comunicacion_max (segundos, el del proceso
   que mas tiempo ha pasado comunicando), las dos de la repeticion mediana.

   El reloj es MPI_Wtime(): una barrera antes de arrancar y, al final, el
   maximo (MPI_MAX) entre todos los procesos, porque el tiempo del conjunto es
   el del mas lento (apartado V.F).

   El coste de hablar (Ejercicio 3, [MED]): cada proceso cronometra aparte el
   tiempo que pasa dentro de intercambia_halos. La fraccion de comunicacion
   es la suma de esos tiempos de todos los procesos entre la suma de sus
   tiempos totales, es decir, la fraccion media del tiempo que un proceso
   pasa comunicando. Incluye tambien lo que un proceso espera a que su vecino
   llegue al intercambio: es el precio de la sincronizacion de cada iteracion,
   que no existia en la version con OpenMP. Se publica la de la repeticion
   cuyo tiempo es la mediana.

   Compilacion:
     mpicc -O3 -march=native -Wall -Wextra -o Lab2_ej3 Lab2_ej3.c heat.c -lm
     mpicc -O3 -march=native -Wall -Wextra -DUSA_DOUBLE -o Lab2_ej3_double \
         Lab2_ej3.c heat.c -lm                                                */
#define _POSIX_C_SOURCE 199309L
#include "heat.h"
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef USA_DOUBLE
#define PRECISION "double"
#define MPI_REAL_T MPI_DOUBLE
#else
#define PRECISION "float"
#define MPI_REAL_T MPI_FLOAT
#endif

/* Cuantas filas globales le tocan al proceso rank, y en que fila global
   empieza su banda. Reparto equilibrado: el resto (N % P) se reparte UNA
   fila de mas a los primeros procesos, no al ultimo. */
static void reparto(int N, int P, int rank, int *filas_propias, int *fila_ini)
{
  int base = N / P;
  int resto = N % P;
  *filas_propias = base + (rank < resto ? 1 : 0);
  *fila_ini = rank * base + (rank < resto ? rank : resto);
}

/* Intercambia las filas fantasma con los vecinos de arriba y abajo.
   buf tiene (propias+2) filas; la fila 1 y la fila 'propias' son las que se
   envian (son las propias pegadas a cada frontera). */
static void intercambia_halos(real *buf, int N, int propias,
                               int arriba, int abajo)
{
  MPI_Sendrecv(buf + (size_t)1 * N, N, MPI_REAL_T, arriba, 0,
               buf + (size_t)(propias + 1) * N, N, MPI_REAL_T, abajo, 0,
               MPI_COMM_WORLD, MPI_STATUS_IGNORE);
  MPI_Sendrecv(buf + (size_t)propias * N, N, MPI_REAL_T, abajo, 1,
               buf + (size_t)0 * N, N, MPI_REAL_T, arriba, 1,
               MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

/* Jacobi con MPI sobre el buffer local de este proceso (ya reservado con
   (propias+2) filas). Reinicializa las dos mallas en cada llamada, igual que
   las otras versiones, para que cada repeticion parta del mismo estado. */
static real *jacobi_mpi(real *u, real *v, int N, int pasos, int modo,
                         int propias, int fila_ini, int arriba, int abajo,
                         double *t_comm)
{
  *t_comm = 0.0;
  for (int li = 0; li < propias + 2; li++)
  {
    int gi = fila_ini - 1 + li; /* fila global que representa este halo/fila propia */
    if (gi >= 0 && gi < N)
    {
      heat_init_fila(u + (size_t)li * N, N, gi);
      heat_init_fila(v + (size_t)li * N, N, gi);
    }
  }

  for (int t = 0; t < pasos; t++)
  {
    double tc = MPI_Wtime();
    intercambia_halos(u, N, propias, arriba, abajo);
    *t_comm += MPI_Wtime() - tc;

    for (int li = 1; li <= propias; li++)
    {
      int gi = fila_ini + (li - 1);
      if (gi == 0 || gi == N - 1)
      {
        continue; /* borde fijo: nunca se actualiza */
      }
      const real *cen = u + (size_t)li * N;
      heat_fila(v + (size_t)li * N, cen - N, cen, cen + N, N, modo);
    }

    real *tmp = u;
    u = v;
    v = tmp;
  }

  return u;
}

/* Una repeticion medida: el tiempo del conjunto (el del proceso mas lento)
   y su desglose de comunicacion. Se ordenan por tiempo para sacar la
   mediana sin separar cada tiempo de su fraccion. */
typedef struct
{
  double t;          /* tiempo del proceso mas lento */
  double frac;       /* fraccion media del tiempo en comunicacion */
  double t_comm_max; /* tiempo de comunicacion del proceso que mas comunica */
} medida_t;

static int compara(const void *a, const void *b)
{
  double x = ((const medida_t *)a)->t;
  double y = ((const medida_t *)b)->t;
  return (x > y) - (x < y);
}

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  int rank, P;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &P);

  if (argc < 4)
  {
    if (rank == 0)
    {
      fprintf(stderr, "uso: mpirun -np P %s N pasos modo [repeticiones] [fichero_campo]\n",
              argv[0]);
    }
    MPI_Finalize();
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

  if (N < 3 || pasos < 0 || (modo != 0 && modo != 1) || reps < 1 || N < P)
  {
    if (rank == 0)
    {
      fprintf(stderr, "parametros no validos (N tiene que ser >= numero de procesos)\n");
    }
    MPI_Finalize();
    return 1;
  }

  int propias, fila_ini;
  reparto(N, P, rank, &propias, &fila_ini);
  int arriba = (rank == 0) ? MPI_PROC_NULL : rank - 1;
  int abajo = (rank == P - 1) ? MPI_PROC_NULL : rank + 1;

  size_t n_local = (size_t)(propias + 2) * N;
  real *u = malloc(n_local * sizeof(real));
  real *v = malloc(n_local * sizeof(real));
  medida_t *t = malloc((size_t)reps * sizeof(medida_t));
  if (!u || !v || !t)
  {
    fprintf(stderr, "rank %d: sin memoria\n", rank);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }

  /* Calentamiento: no se mide */
  double t_comm;
  real *r = jacobi_mpi(u, v, N, pasos, modo, propias, fila_ini, arriba, abajo,
                       &t_comm);

  for (int k = 0; k < reps; k++)
  {
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    r = jacobi_mpi(u, v, N, pasos, modo, propias, fila_ini, arriba, abajo,
                   &t_comm);
    double dt = MPI_Wtime() - t0;

    double suma_dt, suma_comm;
    MPI_Allreduce(&dt, &t[k].t, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&t_comm, &t[k].t_comm_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&dt, &suma_dt, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&t_comm, &suma_comm, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    t[k].frac = suma_comm / suma_dt;
  }
  qsort(t, (size_t)reps, sizeof(medida_t), compara);

  /* Firma local: solo las filas PROPIAS (sin halos), cada una una vez */
  firma_t f_local, f_global;
  firma_inicia(&f_local);
  firma_acumula(&f_local, r + (size_t)1 * N, (size_t)propias * N);

  MPI_Reduce(&f_local.suma, &f_global.suma, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Reduce(&f_local.norma2, &f_global.norma2, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Reduce(&f_local.maxabs, &f_global.maxabs, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

  if (rank == 0)
  {
    printf("mpi,%s,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.12e,%.12e,%.6f,%.4f,%.6f\n",
           PRECISION, N, pasos, modo, P, reps, t[0].t, t[reps / 2].t,
           t[reps - 1].t, f_global.suma, f_global.norma2, f_global.maxabs,
           t[reps / 2].frac, t[reps / 2].t_comm_max);
  }

  if (fichero)
  {
    /* Cada proceso escribe sus filas propias en su posicion del fichero
       global, para poder comparar casilla a casilla con las otras versiones */
    MPI_File fh;
    MPI_File_open(MPI_COMM_WORLD, fichero, MPI_MODE_CREATE | MPI_MODE_WRONLY,
                  MPI_INFO_NULL, &fh);
    MPI_Offset offset = (MPI_Offset)fila_ini * N * sizeof(real);
    MPI_File_write_at(fh, offset, r + (size_t)1 * N, propias * N, MPI_REAL_T,
                       MPI_STATUS_IGNORE);
    MPI_File_close(&fh);
  }

  free(u);
  free(v);
  free(t);
  MPI_Finalize();
  return 0;
}
