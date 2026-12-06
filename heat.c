/* heat.c - PASO 1: estado inicial, modo 0 y bucle de iteraciones */
#include "heat.h"
#include <math.h>

void heat_init_fila(real *fila, int N, int gi)
{
  /* TODO 1: rellena las N columnas de la fila.
     Pista: todo vale T_AMBIENTE salvo una fila global concreta. */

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

void heat_fila(real *dst, const real *arr, const real *cen, const real *aba,
               int N, int modo)
{
  if (modo == 0)
  {
    /* TODO 2: media de las cuatro vecinas, columnas 1..N-2.
       Pista 1: cen aporta dos vecinas (izquierda y derecha).
       Pista 2: la constante, con (real), como en heat.h. Si escribes
       0.25 a secas, en float la cuenta pasa por double. */

    for (int j = 1; j < N - 1; j++)
      dst[j] = (real)0.25 * (arr[j] + aba[j] + cen[j - 1] + cen[j + 1]);
  }
  else
  {
    /* PASO 2: conductividad variable. De momento, vacio. */
  }
}

real *jacobi_seq(real *u, real *v, int N, int pasos, int modo)
{
  /* TODO 3: inicializa las mallas, fila a fila, con heat_init_fila.
     Piensa: heat_fila nunca escribe los bordes. Que habra en los bordes
     de v despues del primer intercambio si solo inicializas u? */

  for (int i = 0; i < N; i++)
  {
    heat_init_fila(u + (size_t)i * N, N, i);
    heat_init_fila(v + (size_t)i * N, N, i);
  }

  /* TODO 4: repite `pasos` veces:
       a) para cada fila interior i, llama a heat_fila
          (la fila i de una malla empieza en  malla + (size_t)i * N)
       b) intercambia los punteros u y v */

  for (int t = 0; t < pasos; t++)
  {
    /* Solo filas interiores */
    for (int i = 1; i < N - 1; i++)
    {
      const real *cen = u + (size_t)i * N;
      heat_fila(v + (size_t)i * N, cen - N, cen, cen + N, N, modo);
    }

    real *tmp = u;
    u = v;
    v = tmp;
  }

  /* Tras el ultimo intercambio, lo nuevo esta en u */
  return u;
}
