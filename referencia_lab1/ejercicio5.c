#include "termo.h"
#include <stdio.h>
#include <omp.h>
int main(int argc,char **argv) {
    if(argc>5) error("Uso: ejercicio5 [N pasos repeticiones hilos]");
    int n=argc>1?entero(argv[1],3):2048,pasos=argc>2?entero(argv[2],1):300;
    int reps=argc>3?entero(argv[3],1):4,p=argc>4?entero(argv[4],1):12;
    const int trozos[]={0,1,4,16,64,1,4,16,64,1};
    puts("planificacion,trozo,n,pasos,hilos,reales,reps,criterio,segundos,checksum");
    for(int k=0;k<10;k++) {
        omp_sched_t tipo=k<5?omp_sched_static:k<9?omp_sched_dynamic:omp_sched_guided;
        const char *nombre=k<5?"static":k<9?"dynamic":"guided";
        omp_set_schedule(tipo,trozos[k]); comprueba_variante(n,pasos,p,1);
        Resultado z=mide(n,pasos,reps,1,p);
        printf("%s,%d,%d,%d,%d,%d,%d,minimo,%.12g,%.17g\n",nombre,trozos[k],n,pasos,p,z.reales,reps,z.segundos,z.checksum);
    }
    return 0;
}
