#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 199309L
#endif

#include "termo.h"
#include "crono.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <float.h>
#include <omp.h>
/* Auxiliar de los ejercicios 3 y 6. Cada hilo hace el MISMO trabajo.
   Techo aritmetico orientativo, dependiente del nucleo elegido; no universal. */
int main(int argc,char **argv) {
    if(argc>4) error("Uso: techo_maquina [iteraciones elementos_stream reps]");
    int it=argc>1?entero(argv[1],1):100000000;
    int n=argc>2?entero(argv[2],1):40000000;
    int reps=argc>3?entero(argv[3],1):4;
    if((size_t)n>SIZE_MAX/sizeof(double)) error("vector demasiado grande");
    double *a=malloc((size_t)n*sizeof(double)),*b=malloc((size_t)n*sizeof(double)),*c=malloc((size_t)n*sizeof(double));
    if(!a || !b || !c) error("no hay memoria para STREAM");
    omp_set_dynamic(0); double t1=0;
    puts("hilos,reales,reps,criterio,calculo_s,techo_speedup,stream_s,GBs24,GBs32,barrera_s,checksum");
    for(int h=0;h<8;h++) {
        int p=HILOS[h],reales=0; omp_set_num_threads(p);
        double tc=DBL_MAX,tm=DBL_MAX,tb=DBL_MAX,s=0;
        for(int q=0;q<reps;q++) {
            double suma=0,t0=reloj();
            #pragma omp parallel default(none) shared(it,reales) reduction(+:suma)
            {
                #pragma omp single
                reales=omp_get_num_threads();
                double x=0.5;
                for(int k=0;k<it;k++) x=x*0.9999999+0.0000001;
                suma+=x;
            }
            double dt=reloj()-t0; if(dt<tc) tc=dt; s+=suma;
            #pragma omp parallel for default(none) shared(a,b,c,n) schedule(static)
            for(int i=0;i<n;i++) { a[i]=0; b[i]=1+(i%17)*0.01; c[i]=2; }
            /* Calentamiento fuera del crono, arrays mayores que la LLC. */
            #pragma omp parallel for default(none) shared(a,b,c,n) schedule(static)
            for(int i=0;i<n;i++) a[i]=b[i]+3*c[i];
            t0=reloj();
            #pragma omp parallel for default(none) shared(a,b,c,n) schedule(static)
            for(int i=0;i<n;i++) a[i]=b[i]+3*c[i];
            dt=reloj()-t0; if(dt<tm) tm=dt;
            for(int i=0;i<n;i++) s+=a[i];
            /* Equipo ya creado al empezar el crono de las barreras. */
            double inicio=0,fin=0;
            #pragma omp parallel default(none) shared(inicio,fin)
            {
                #pragma omp master
                inicio=reloj();
                for(int k=0;k<10000;k++) {
                    #pragma omp barrier
                }
                #pragma omp master
                fin=reloj();
            }
            dt=(fin-inicio)/10000; if(dt<tb) tb=dt;
        }
        if(reales!=p) error("equipo real distinto del solicitado");
        if(h==0) t1=tc;
        printf("%d,%d,%d,minimo,%.12g,%.9g,%.12g,%.9g,%.9g,%.12g,%.17g\n",p,reales,reps,tc,p*t1/tc,tm,24.0*n/tm/1e9,32.0*n/tm/1e9,tb,s);
    }
    free(a); free(b); free(c); return 0;
}
