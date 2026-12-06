/* heat.h - definicion del problema, comun a las cuatro versiones */
#ifndef HEAT_H
#define HEAT_H
#include <stddef.h>

/* El tipo se declara UNA vez: -DUSA_DOUBLE al compilar vuelve a double */
#ifdef USA_DOUBLE
typedef double real;
#define EXP exp
#else
typedef float real;
#define EXP expf
#endif

#define T_CALIENTE ((real)100.0)
#define T_AMBIENTE ((real)20.0)
#define ARR_BETA   ((real)0.004)

/* Rellena la fila GLOBAL gi (N columnas) con el estado inicial */
void heat_init_fila(real *fila, int N, int gi);

/* Actualiza las columnas 1..N-2 de una fila interior.
   arr, cen, aba = filas VIEJAS de arriba, la propia y la de abajo */
void heat_fila(real *dst, const real *arr, const real *cen,
               const real *aba, int N, int modo);

/* Jacobi secuencial. u y v son mallas N*N ya reservadas.
   Devuelve el puntero (u o v) donde ha quedado el resultado final */
real *jacobi_seq(real *u, real *v, int N, int pasos, int modo);

#endif
