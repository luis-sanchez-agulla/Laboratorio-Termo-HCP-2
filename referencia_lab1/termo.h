#ifndef TERMO_H
#define TERMO_H

#include <stddef.h>

/* La fila superior prevalece en las dos esquinas superiores. */
#define IDX(i, j, N) ((size_t)(i) * (N) + (j))

typedef struct {
    double *u;
    double *v;
    int n;
} Malla;

typedef struct {
    int pasos;
    int reales;
    int fisica;
    double residuo;
    double segundos;
    double checksum;
} Resultado;

extern const int HILOS[8];

/* Lectura de parametros. El reloj lo proporciona crono.h. */
void error(const char *mensaje);
int entero(const char *texto, int minimo);
double real(const char *texto);

/* Mallas y operaciones secuenciales comunes. */
Malla reserva(int n);
void libera(Malla *m);
void inicializa(Malla *m);
void paso_jacobi(const double *u, double *un, int N);
double residuo(const double *u, const double *un, int N);
double celda(const double *u, size_t k, int n);
double checksum(const Malla *m);
int fisica(const Malla *m);

/* Simulacion, verificacion y medicion para los ejercicios. */
Resultado simula(Malla *m, int pasos, double tol, int variante);
int verifica(const Malla *a, const Malla *b, double *dmax, double *drel);
Resultado mide(int n, int pasos, int reps, int variante, int hilos);
#ifdef _OPENMP
void comprueba_variante(int n, int pasos, int hilos, int variante);
#endif

#endif
