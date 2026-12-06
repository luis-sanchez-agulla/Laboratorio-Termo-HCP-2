#include "termo.h"
#include <stdio.h>
#include <math.h>
#include <limits.h>
#include <omp.h>
int main(int argc,char **argv) {
    if(argc>4) error("Uso: ejercicio4 [N1 pasos repeticiones]");
    int n1=argc>1?entero(argv[1],3):1024,pasos=argc>2?entero(argv[2],1):300,reps=argc>3?entero(argv[3],1):4;
    double t1=0; omp_set_schedule(omp_sched_static,0);
    puts("n,pasos,hilos,reales,reps,criterio,bytes_buffers,celdas_por_hilo,segundos,eficiencia_debil,checksum");
    for(int h=0;h<8;h++) {
        int p=HILOS[h]; double tam=round(n1*sqrt((double)p));
        if(tam>INT_MAX) error("N demasiado grande");
        int n=(int)tam; comprueba_variante(n,pasos,p,1);
        Resultado z=mide(n,pasos,reps,1,p); if(h==0) t1=z.segundos;
        printf("%d,%d,%d,%d,%d,minimo,%.0f,%.9g,%.12g,%.9g,%.17g\n",n,pasos,p,z.reales,reps,16.0*n*n,(double)(n-2)*(n-2)/p,z.segundos,t1/z.segundos,z.checksum);
    }
    return 0;
}
