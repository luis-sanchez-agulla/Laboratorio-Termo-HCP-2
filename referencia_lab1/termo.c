/* clock_gettime debe estar declarado tambien al compilar con -std=c11. */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 199309L
#endif

#include "termo.h"
#include "crono.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <float.h>
#ifdef _OPENMP
#include <omp.h>
#endif

const int HILOS[8] = {1, 2, 4, 8, 12, 16, 20, 24};

void error(const char *s) { fprintf(stderr,"Error: %s\n",s); exit(EXIT_FAILURE); }
int entero(const char *s, int minimo) {
    char *fin; errno=0; long x=strtol(s,&fin,10);
    if (errno || !*s || *fin || x<minimo || x>INT_MAX) error("parametro entero fuera de rango");
    return (int)x;
}
double real(const char *s) {
    char *fin; errno=0; double x=strtod(s,&fin);
    if (errno || !*s || *fin || !isfinite(x) || x<=0) error("parametro real positivo no valido");
    return x;
}
Malla reserva(int n) {
    if ((size_t)n>SIZE_MAX/(size_t)n/sizeof(double)) error("malla demasiado grande");
    size_t bytes=(size_t)n*n*sizeof(double);
    Malla m={malloc(bytes),malloc(bytes),n};
    if (!m.u || !m.v) error("no hay memoria para los dos buffers");
    return m;
}
void libera(Malla *m) { free(m->u); free(m->v); }
void inicializa(Malla *m) {
    size_t total=(size_t)m->n*m->n;
    for (size_t k=0;k<total;k++) m->u[k]=m->v[k]=0;
    for (int j=0;j<m->n;j++) m->u[j]=m->v[j]=100;
}
double celda(const double *u,size_t k,int n) {
    return (u[k-1] + u[k+1] + u[k-n] + u[k+n]) / 4.0;
}
/* Un paso secuencial: solo actualiza el interior del buffer nuevo. */
void paso_jacobi(const double *u, double *un, int N)
{
    for (int i = 1; i < N - 1; i++) {
        for (int j = 1; j < N - 1; j++) {
            un[IDX(i, j, N)] = celda(u, IDX(i, j, N), N);
        }
    }
}

/* Se llama antes de intercambiar los punteros de ambos buffers. */
double residuo(const double *u, const double *un, int N)
{
    double r = 0.0;
    for (int i = 1; i < N - 1; i++) {
        for (int j = 1; j < N - 1; j++) {
            double d = fabs(un[IDX(i, j, N)] - u[IDX(i, j, N)]);
            if (d > r) {
                r = d;
            }
        }
    }
    return r;
}

double checksum(const Malla *m) {
    double s=0;
    for (int i=1;i<m->n-1;i++) for (int j=1;j<m->n-1;j++) s+=m->u[(size_t)i*m->n+j];
    return s;
}
int fisica(const Malla *m) {
    int n=m->n;
    for(int i=0;i<n;i++) for(int j=0;j<n;j++) {
        double x=m->u[(size_t)i*n+j];
        if(!isfinite(x) || x<0 || x>100) return 0;
        if(i==0 && x!=100) return 0;
        if(i>0 && (i==n-1 || j==0 || j==n-1) && x!=0) return 0;
    }
    return 1;
}
/* variante: 0 secuencial;
   1 parallel for: paso y residuo en dos bucles, como la secuencial (base);
   2 = 1 + paso y residuo fusionados en un solo recorrido;
   3 = 2 + region paralela persistente;
   4 = 3 + collapse(2).
   Cada variante cambia una sola cosa respecto a la anterior.
   El bucle temporal nunca se reparte. */
Resultado simula(Malla *m,int pasos,double tol,int variante) {
    double *u=m->u,*v=m->v,r=0,anterior=DBL_MAX;
    int n=m->n,hechos=0,reales=1,ok=1;
    double t0=reloj();
#ifdef _OPENMP
    if(variante>=3) {
        int parar = 0;
        #pragma omp parallel default(none) shared(u,v,r,anterior,hechos,reales,ok,n,pasos,tol,variante,parar)
        {
            #pragma omp single
            reales=omp_get_num_threads();
            for(int t=0;t<pasos;t++) {
                #pragma omp single
                r=0;
                if(variante==4) {
                    #pragma omp for collapse(2) schedule(runtime) reduction(max:r)
                    for(int i=1;i<n-1;i++) for(int j=1;j<n-1;j++) {
                        size_t k=(size_t)i*n+j; v[k]=celda(u,k,n);
                        double d=fabs(v[k]-u[k]); if(d>r) r=d;
                    }
                } else {
                    #pragma omp for schedule(runtime) reduction(max:r)
                    for(int i=1;i<n-1;i++) for(int j=1;j<n-1;j++) {
                        size_t k=(size_t)i*n+j; v[k]=celda(u,k,n);
                        double d=fabs(v[k]-u[k]); if(d>r) r=d;
                    }
                }
                /* El for termina con barrera: nadie intercambia antes de terminar.
                   single termina con barrera: todos ven punteros y parada nuevos. */
                #pragma omp single
                {
                    if(r>anterior+1e-12) ok=0;
                    anterior=r; double *tmp=u; u=v; v=tmp; hechos++;
                    parar = tol > 0 && r < tol;
                }
                /* r se reinicia al empezar el paso siguiente. La decision de
                   parada debe seguir estable hasta que todos la hayan leido. */
                if (parar) break;
            }
        }
    } else
#else
    if(variante) error("esta variante requiere OpenMP");
#endif
    {
        for(int t=0;t<pasos;t++) {
            r=0;
#ifdef _OPENMP
            if(variante==1) {
                /* Paso de Jacobi repartido por filas. */
                #pragma omp parallel for default(none) shared(u,v,n,reales) schedule(runtime)
                for(int i=1;i<n-1;i++) {
                    if(i==1) reales=omp_get_num_threads();
                    for(int j=1;j<n-1;j++) {
                        size_t k=(size_t)i*n+j;
                        v[k]=celda(u,k,n);
                    }
                }
                /* Residuo en un segundo recorrido, igual que la version
                   secuencial, para que el speedup compare el mismo algoritmo. */
                #pragma omp parallel for default(none) shared(u,v,n) schedule(runtime) reduction(max:r)
                for(int i=1;i<n-1;i++) {
                    for(int j=1;j<n-1;j++) {
                        size_t k=(size_t)i*n+j;
                        double d=fabs(v[k]-u[k]);
                        if(d>r) r=d;
                    }
                }
            } else if(variante==2) {
                /* Un solo recorrido: se calcula la celda y su cambio a la vez. */
                #pragma omp parallel for default(none) shared(u,v,n,reales) schedule(runtime) reduction(max:r)
                for(int i=1;i<n-1;i++) {
                    if(i==1) reales=omp_get_num_threads();
                    for(int j=1;j<n-1;j++) {
                        size_t k=(size_t)i*n+j;
                        v[k]=celda(u,k,n);
                        double d=fabs(v[k]-u[k]);
                        if(d>r) r=d;
                    }
                }
            } else
#endif
            {
                paso_jacobi(u, v, n);
                r = residuo(u, v, n);
            }
            if(r>anterior+1e-12) ok=0;
            anterior=r; double *tmp=u; u=v; v=tmp; hechos++;
            if(tol>0 && r<tol) break;
        }
    }
    double dt=reloj()-t0;
    m->u=u; m->v=v;
    Resultado z={hechos,reales,ok && fisica(m),r,dt,checksum(m)};
    return z;
}
int verifica(const Malla *a,const Malla *b,double *dmax,double *drel) {
    *dmax=0;
    for(size_t k=0;k<(size_t)a->n*a->n;k++) {
        double d=fabs(a->u[k]-b->u[k]);
        if(!isfinite(d)) { *dmax=INFINITY; break; }
        if(d>*dmax) *dmax=d;
    }
    *drel=fabs(checksum(a)-checksum(b))/fmax(1,fabs(checksum(b)));
    return *dmax<=1e-9 && isfinite(*drel) && *drel<=1e-9;
}
Resultado mide(int n,int pasos,int reps,int variante,int hilos) {
    Malla m=reserva(n); Resultado mejor={0}; mejor.segundos=DBL_MAX;
#ifdef _OPENMP
    omp_set_dynamic(0); omp_set_num_threads(hilos);
#else
    (void)hilos;
#endif
    for(int q=0;q<reps;q++) {
        inicializa(&m); Resultado z=simula(&m,pasos,0,variante);
        if(z.reales!=hilos || !z.fisica) error("hilos reales o comprobacion fisica incorrectos");
        if(z.segundos<mejor.segundos) mejor=z;
    }
    libera(&m); return mejor;
}
#ifdef _OPENMP
void comprueba_variante(int n,int pasos,int hilos,int variante) {
    Malla a=reserva(n),b=reserva(n); inicializa(&a); inicializa(&b);
    omp_set_dynamic(0); omp_set_num_threads(hilos);
    simula(&a,pasos,0,0); Resultado z=simula(&b,pasos,0,variante);
    double dm,dr; int ok=verifica(&a,&b,&dm,&dr);
    fprintf(stderr,"verificacion: n=%d hilos=%d reales=%d variante=%d dmax=%.3e drel=%.3e %s\n",n,hilos,z.reales,variante,dm,dr,ok?"OK":"FALLO");
    if(!ok || !z.fisica || z.reales!=hilos) error("verificacion rechazada; no se mide");
    libera(&a); libera(&b);
}
#endif
