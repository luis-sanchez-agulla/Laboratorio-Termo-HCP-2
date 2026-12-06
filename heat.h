/* heat.h - definicion del problema, comun a las cuatro versiones */
#ifndef HEAT_H
#define HEAT_H
#include <stddef.h>

/* El tipo se declara UNA vez: -DUSA_DOUBLE al compilar vuelve a double */
#ifdef USA_DOUBLE
typedef double real;
#else
typedef float real;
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

/* --- verificacion -------------------------------------------------------- */

/* Firma de un campo, acumulada en double aunque el campo sea float.
   norma2 guarda la SUMA DE CUADRADOS (la norma euclidea es su raiz): asi la
   firma global de MPI sale sumando las firmas locales. */
typedef struct
{
  double suma;
  double norma2;
  double maxabs;
} firma_t;

/* Pone la firma a cero antes de acumular */
void firma_inicia(firma_t *f);

/* Anade n valores del campo u a la firma */
void firma_acumula(firma_t *f, const real *u, size_t n);

/* 1 si las tres componentes de a coinciden con las de la referencia b
   con un error relativo <= tol; 0 si alguna no */
int firma_ok(firma_t a, firma_t b, double tol);

/* Mayor diferencia absoluta casilla a casilla entre dos campos */
double campo_dif_max(const real *a, const real *b, size_t n);

#endif