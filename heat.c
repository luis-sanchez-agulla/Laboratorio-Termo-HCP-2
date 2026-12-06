/* heat.c - estado inicial, los dos modos del paso de Jacobi, la referencia
   secuencial y la firma numerica. Lo usan igual el secuencial, OpenMP y MPI. */
#include "heat.h"
#include <math.h>

/* La exponencial en la misma precision que el campo: expf en float y exp en
   double. Con exp a secas, en float la cuenta pasaria por double. */
#ifdef USA_DOUBLE
#define REXP exp
#else
#define REXP expf
#endif

void heat_init_fila(real *fila, int N, int gi)
{
  /* La fila 0 es el borde caliente, esquinas incluidas; los otros tres
     bordes y el interior empiezan a temperatura ambiente. */
  real t;
  if (gi == 0)
  {
    t = T_CALIENTE;
  }
  else
  {
    t = T_AMBIENTE;
  }

  for (int i = 0; i < N; i++)
  {
    fila[i] = t;
  }
}

/* Conductividad a temperatura t: k(T) = e^(-beta (T - T0)), con T0 = 20 */
static real conductividad(real t)
{
  return REXP(-ARR_BETA * (t - T_AMBIENTE));
}

void heat_fila(real *dst, const real *arr, const real *cen, const real *aba,
               int N, int modo)
{
  if (modo == 0)
  {
    /* Media de las cuatro vecinas VIEJAS: arriba, abajo, izquierda y
       derecha. La constante va con (real) para que la cuenta sea en float. */
    for (int j = 1; j < N - 1; j++)
    {
      dst[j] = (real)0.25 * (arr[j] + aba[j] + cen[j - 1] + cen[j + 1]);
    }
  }
  else
  {
    /* Media ponderada por la conductividad de cada vecina. Cada k se
       calcula UNA vez y sirve para el numerador y el denominador: cuatro
       exponenciales por casilla, no ocho. */
    for (int j = 1; j < N - 1; j++)
    {
      real ka = conductividad(arr[j]);
      real kb = conductividad(aba[j]);
      real ki = conductividad(cen[j - 1]);
      real kd = conductividad(cen[j + 1]);

      real num = ka * arr[j] + kb * aba[j] + ki * cen[j - 1] + kd * cen[j + 1];
      real den = ka + kb + ki + kd;
      dst[j] = num / den;
    }
  }
}

real *jacobi_seq(real *u, real *v, int N, int pasos, int modo)
{
  /* Se inicializan LAS DOS mallas: heat_fila nunca escribe los bordes, asi
     que tras el primer intercambio los bordes de v ya tienen que estar bien. */
  for (int i = 0; i < N; i++)
  {
    heat_init_fila(u + (size_t)i * N, N, i);
    heat_init_fila(v + (size_t)i * N, N, i);
  }

  for (int t = 0; t < pasos; t++)
  {
    /* Solo las filas interiores; los bordes son fijos */
    for (int i = 1; i < N - 1; i++)
    {
      const real *cen = u + (size_t)i * N;
      heat_fila(v + (size_t)i * N, cen - N, cen, cen + N, N, modo);
    }

    /* Lo recien calculado pasa a ser la malla vieja */
    real *tmp = u;
    u = v;
    v = tmp;
  }

  /* Tras el ultimo intercambio, lo nuevo esta en u */
  return u;
}

/* --- verificacion -------------------------------------------------------- */

void firma_inicia(firma_t *f)
{
  f->suma = 0.0;
  f->norma2 = 0.0;
  f->maxabs = 0.0;
}

void firma_acumula(firma_t *f, const real *u, size_t n)
{
  for (size_t k = 0; k < n; k++)
  {
    /* Se acumula siempre en double, aunque el campo sea float */
    double x = (double)u[k];
    f->suma += x;
    f->norma2 += x * x;
    if (fabs(x) > f->maxabs)
    {
      f->maxabs = fabs(x);
    }
  }
}

/* Error relativo de x frente a la referencia r */
static double error_relativo(double x, double r)
{
  double den = fabs(r);
  if (den < 1e-300)
  {
    den = 1e-300;
  }
  return fabs(x - r) / den;
}

int firma_ok(firma_t a, firma_t b, double tol)
{
  int ok_suma = error_relativo(a.suma, b.suma) <= tol;
  int ok_norma = error_relativo(a.norma2, b.norma2) <= tol;
  int ok_max = error_relativo(a.maxabs, b.maxabs) <= tol;
  return ok_suma && ok_norma && ok_max;
}

double campo_dif_max(const real *a, const real *b, size_t n)
{
  double d = 0.0;
  for (size_t k = 0; k < n; k++)
  {
    double x = fabs((double)a[k] - (double)b[k]);
    if (x > d)
    {
      d = x;
    }
  }
  return d;
}