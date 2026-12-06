#include "termo.h"
#include <stdio.h>
#include <omp.h>
/* Variantes acumulativas, una sola modificacion cada una:
   base -> fusion (paso y residuo en un recorrido)
        -> persistente (el equipo se crea una vez)
        -> persistente_collapse (reparto por celdas con collapse(2)).
   Elegir y justificar las hipotesis definitivas con las medidas propias. */
int main(int argc,char **argv) {
    if(argc!=6) error("Uso: ejercicio6 N pasos repeticiones hilos Tseq");
    int n=entero(argv[1],3),pasos=entero(argv[2],1),reps=entero(argv[3],1),p=entero(argv[4],1);
    double ts=real(argv[5]),prev=0; omp_set_schedule(omp_sched_static,0);
    const char *nombres[]={"base","fusion","persistente","persistente_collapse"};
    puts("variante,n,pasos,hilos,reales,reps,criterio,segundos,speedup_absoluto,mejora_anterior,GBs_modelo16,GBs_modelo24,checksum");
    for(int v=1;v<=4;v++) {
        comprueba_variante(n,pasos,p,v); Resultado z=mide(n,pasos,reps,v,p);
        double celdas=(double)(n-2)*(n-2)*pasos;
        printf("%s,%d,%d,%d,%d,%d,minimo,%.12g,%.9g,%.9g,%.9g,%.9g,%.17g\n",nombres[v-1],n,pasos,p,z.reales,reps,z.segundos,ts/z.segundos,v==1?1:prev/z.segundos,16*celdas/z.segundos/1e9,24*celdas/z.segundos/1e9,z.checksum);
        prev=z.segundos;
    }
    return 0;
}