#include "termo.h"
#include <stdio.h>
#include <omp.h>
/* Tseq procede del ejecutable del ejercicio 1 SIN OpenMP, misma N/pasos.
   El guion ejecutar.py hace tambien el barrido de la malla pequena. */
int main(int argc,char **argv) {
    if(argc!=5) error("Uso: ejercicio3 N pasos repeticiones Tseq");
    int n=entero(argv[1],3),pasos=entero(argv[2],1),reps=entero(argv[3],1);
    double ts=real(argv[4]); omp_set_schedule(omp_sched_static,0);
    puts("n,pasos,hilos,reales,reps,criterio,segundos,speedup_absoluto,eficiencia,amdahl_efectivo,checksum");
    for(int h=0;h<8;h++) {
        int p=HILOS[h]; comprueba_variante(n,pasos,p,1);
        Resultado z=mide(n,pasos,reps,1,p); double s=ts/z.segundos;
        /* Fraccion efectiva de Karp-Flatt: puede salir negativa o variar con p.
           No interpretarla como una parte serie fisica constante. */
        double f=p>1?(1/s-1.0/p)/(1-1.0/p):0;
        printf("%d,%d,%d,%d,%d,minimo,%.12g,%.9g,%.9g,%.9g,%.17g\n",n,pasos,p,z.reales,reps,z.segundos,s,s/p,f,z.checksum);
    }
    return 0;
}
