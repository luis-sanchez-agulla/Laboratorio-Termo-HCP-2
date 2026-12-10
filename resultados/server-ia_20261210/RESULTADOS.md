# Resultados de TermoHPC II en server-ia

Campaña real del 10 de diciembre de 2026. CPU AMD Ryzen 5 5600X, 6 núcleos y 12 hilos; GPU NVIDIA GeForce RTX 3060 de 12 GiB. Las cifras de los borradores del portátil de los compañeros pertenecen a otro equipo.

## Método y reproducibilidad

Una ejecución de calentamiento y cinco repeticiones medidas por configuración. Se usa la mediana. Las excepciones de los microbenchmarks constan en registros.jsonl. Modo 0 con 200 pasos y modo 1 con 50 en fuerte, débil y comparación. El ensayo de precisión conserva los 300 pasos del enunciado. OMP_PLACES=cores, OMP_PROC_BIND=spread y MPI con --bind-to none. OpenMP llega a 24 hilos y MPI a 12 procesos aunque la máquina tiene 12 procesadores lógicos. La ficha completa, las versiones y los hashes están en entorno.json y fuentes_sha256.json.

Los relojes CPU incluyen la inicialización de las dos mallas dentro de la función Jacobi. Los eventos GPU cubren dos subidas, todas las iteraciones y una bajada, excluyendo inicialización host y reservas. Esta asimetría favorece la GPU en trabajos pequeños y se declara al interpretar el cruce. Las fases publicadas pertenecen a la misma repetición mediana del tiempo total.

## Ejercicio 1

Predicción previa del cociente double/float por tráfico de datos: aproximadamente 2.

| N | pasos | float_s | double_s | double_div_float |
| --- | --- | --- | --- | --- |
| 2048 | 300 | 0.206038 | 0.767358 | 3.72435 |
| 4096 | 300 | 1.99438 | 4.17454 | 2.09315 |
| 8192 | 300 | 7.42347 | 15.2492 | 2.05418 |

| N | pasos | modo | t_min_s | mediana_s | t_max_s |
| --- | --- | --- | --- | --- | --- |
| 1024 | 200 | 0 | 0.024923 | 0.02493 | 0.024964 |
| 2048 | 200 | 0 | 0.143493 | 0.144587 | 0.145441 |
| 4096 | 200 | 0 | 1.40162 | 1.40227 | 1.40308 |
| 8192 | 200 | 0 | 4.98034 | 4.98249 | 4.98805 |
| 1024 | 50 | 1 | 0.493442 | 0.508658 | 0.508899 |
| 1254 | 200 | 0 | 0.036248 | 0.036272 | 0.036296 |
| 1448 | 200 | 0 | 0.050422 | 0.050458 | 0.050629 |
| 1774 | 200 | 0 | 0.078709 | 0.079299 | 0.079729 |

El caso trivial de 8×8 con un paso da u[1,1]=40, u[1,3]=40 y u[2,3]=20. Campo completo en trivial.json.

La diferencia al usar OpenMP con un hilo se obtiene comparando fuerte.csv (omp, un trabajador) con t_base_s. Puede incluir ruido y cambios de inicialización además del coste de la región paralela.

## Ejercicio 2

Tolerancia de firma relativa 1e-5 y de campo absoluta 1e-3 grados, declaradas antes de ejecutar. CPU y GPU modo 0 exigen diferencia de campo exactamente cero. La norma euclídea es sqrt(norma2); la salida C guarda la suma de cuadrados para poder reducirla por MPI. Los campos se acumulan en double. Ver verificacion.txt y campos_gpu.json.

| version | modo | trabajadores | suma | suma_cuadrados | norma_euclidea | maxabs | error_relativo_firma | diferencia_campo | veredicto |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sec | 0 | 1 | 2.2045e+07 | 5.13973e+08 | 22671 | 100 | 0 | 0 | OK (campo exacto) |
| omp | 0 | 1 | 2.2045e+07 | 5.13973e+08 | 22671 | 100 | 0 | 0 | OK (campo exacto) |
| omp | 0 | 4 | 2.2045e+07 | 5.13973e+08 | 22671 | 100 | 0 | 0 | OK (campo exacto) |
| omp | 0 | 8 | 2.2045e+07 | 5.13973e+08 | 22671 | 100 | 0 | 0 | OK (campo exacto) |
| mpi | 0 | 1 | 2.2045e+07 | 5.13973e+08 | 22671 | 100 | 0 | 0 | OK (campo exacto) |
| mpi | 0 | 4 | 2.2045e+07 | 5.13973e+08 | 22671 | 100 | 0 | 0 | OK (campo exacto) |
| mpi | 0 | 8 | 2.2045e+07 | 5.13973e+08 | 22671 | 100 | 0 | 0 | OK (campo exacto) |
| cuda | 0 | 256 | 2.2045e+07 | 5.13973e+08 | 22671 | 100 | 0 | 0 | OK (campo exacto) |
| sec | 1 | 1 | 2.19141e+07 | 5.00457e+08 | 22370.9 | 100 | 0 | 0 | OK (campo exacto) |
| omp | 1 | 1 | 2.19141e+07 | 5.00457e+08 | 22370.9 | 100 | 0 | 0 | OK (campo exacto) |
| omp | 1 | 4 | 2.19141e+07 | 5.00457e+08 | 22370.9 | 100 | 0 | 0 | OK (campo exacto) |
| omp | 1 | 8 | 2.19141e+07 | 5.00457e+08 | 22370.9 | 100 | 0 | 0 | OK (campo exacto) |
| mpi | 1 | 1 | 2.19141e+07 | 5.00457e+08 | 22370.9 | 100 | 0 | 0 | OK (campo exacto) |
| mpi | 1 | 4 | 2.19141e+07 | 5.00457e+08 | 22370.9 | 100 | 0 | 0 | OK (campo exacto) |
| mpi | 1 | 8 | 2.19141e+07 | 5.00457e+08 | 22370.9 | 100 | 0 | 0 | OK (campo exacto) |
| cuda | 1 | 256 | 2.19141e+07 | 5.00457e+08 | 22370.9 | 100 | 3.02e-08 | 3.81e-05 | OK (dentro de tolerancia) |

## Ejercicio 3

| modo | N | pasos | procesos | t_s | comunicacion_pct | t_comm_max_s |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 2048 | 200 | 1 | 0.147152 | 0.01 | 2.1e-05 |
| 0 | 2048 | 200 | 2 | 0.08346 | 4.13 | 0.005302 |
| 0 | 2048 | 200 | 4 | 0.059294 | 5.31 | 0.004264 |
| 0 | 2048 | 200 | 8 | 0.055239 | 19.29 | 0.018549 |
| 0 | 2048 | 200 | 12 | 0.05063 | 15.66 | 0.012134 |
| 0 | 8192 | 200 | 1 | 4.89908 | 0 | 8.8e-05 |
| 0 | 8192 | 200 | 2 | 4.58709 | 1.99 | 0.177235 |
| 0 | 8192 | 200 | 4 | 4.85133 | 1.28 | 0.098905 |
| 0 | 8192 | 200 | 8 | 5.16386 | 11.61 | 1.21894 |
| 0 | 8192 | 200 | 12 | 5.35753 | 6.8 | 0.54307 |
| 1 | 2048 | 50 | 1 | 2.03902 | 0 | 7e-06 |
| 1 | 2048 | 50 | 2 | 1.02138 | 0.08 | 0.000938 |
| 1 | 2048 | 50 | 4 | 0.513871 | 0.22 | 0.001607 |
| 1 | 2048 | 50 | 8 | 0.547799 | 26.04 | 0.28433 |
| 1 | 2048 | 50 | 12 | 0.373681 | 1.37 | 0.010067 |
| 1 | 8192 | 50 | 1 | 32.6777 | 0 | 1.9e-05 |
| 1 | 8192 | 50 | 2 | 16.4026 | 0.16 | 0.050543 |
| 1 | 8192 | 50 | 4 | 8.24008 | 0.22 | 0.024799 |
| 1 | 8192 | 50 | 8 | 8.88617 | 25.82 | 4.56312 |
| 1 | 8192 | 50 | 12 | 6.09893 | 2.14 | 0.155561 |

![Comunicación](comunicacion.png)

La fracción es suma(t_comm)/suma(t_total) entre procesos y corresponde a la repetición mediana. Incluye esperas a los vecinos. El tiempo total publicado es el máximo entre procesos.

## Ejercicio 4

| modo | N | pasos | subida_ms | kernel_ms | bajada_ms | total_ms | transferencia_pct | lanzamiento_estimado_us |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 32 | 200 | 0.0099 | 0.3482 | 0.0073 | 0.3654 | 4.70717 | 1.741 |
| 0 | 128 | 200 | 0.026 | 0.3482 | 0.0148 | 0.389 | 10.4884 | 1.741 |
| 0 | 512 | 200 | 0.1912 | 0.8358 | 0.1211 | 1.1481 | 27.2015 | 4.179 |
| 0 | 1024 | 200 | 0.5236 | 5.6104 | 0.3832 | 6.5172 | 13.914 | 28.052 |
| 0 | 2048 | 200 | 2.9223 | 21.2758 | 1.5231 | 25.7212 | 17.283 | 106.379 |
| 0 | 4096 | 200 | 11.0847 | 84.1968 | 5.7685 | 101.05 | 16.6781 | 420.984 |
| 0 | 8192 | 200 | 45.3058 | 336.063 | 24.4625 | 405.831 | 17.1914 | 1680.32 |
| 1 | 32 | 50 | 0.01 | 0.0901 | 0.0076 | 0.1077 | 16.3417 | 1.802 |
| 1 | 128 | 50 | 0.0266 | 0.0932 | 0.0148 | 0.1346 | 30.7578 | 1.864 |
| 1 | 512 | 50 | 0.1902 | 0.2935 | 0.1168 | 0.6005 | 51.1241 | 5.87 |
| 1 | 1024 | 50 | 0.5352 | 1.4333 | 0.4012 | 2.3697 | 39.5156 | 28.666 |
| 1 | 2048 | 50 | 2.6166 | 5.42 | 1.4865 | 9.5231 | 43.0858 | 108.4 |
| 1 | 4096 | 50 | 11.1134 | 21.4175 | 5.7572 | 38.2881 | 44.0623 | 428.35 |
| 1 | 8192 | 50 | 45.2011 | 85.3199 | 24.1028 | 154.624 | 44.821 | 1706.4 |

![Fases GPU](gpu_fases.png)

En N=32 el tiempo del kernel dividido entre los pasos estima el coste por lanzamiento más el pequeño kernel y el despacho host; es una cota experimental, no un lanzamiento vacío aislado.

| modo | bx | by | N | pasos | total_s | kernel_ms |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 32 | 8 | 4096 | 200 | 0.101336 | 84.1027 |
| 0 | 16 | 16 | 4096 | 200 | 0.102303 | 85.21 |
| 0 | 8 | 32 | 4096 | 200 | 0.107497 | 90.4579 |
| 0 | 64 | 4 | 4096 | 200 | 0.100939 | 83.7417 |
| 0 | 32 | 4 | 4096 | 200 | 0.100138 | 83.2707 |
| 0 | 16 | 8 | 4096 | 200 | 0.100886 | 84.0737 |
| 1 | 32 | 8 | 4096 | 50 | 0.038379 | 21.4215 |
| 1 | 16 | 16 | 4096 | 50 | 0.038453 | 21.7432 |
| 1 | 8 | 32 | 4096 | 50 | 0.040234 | 23.2566 |
| 1 | 64 | 4 | 4096 | 50 | 0.038097 | 21.3585 |
| 1 | 32 | 4 | 4096 | 50 | 0.037948 | 21.2223 |
| 1 | 16 | 8 | 4096 | 50 | 0.038223 | 21.446 |

![Geometría](geometria.png)

La campaña usa 32×8 para la comparación común. La tabla permite valorar cuánto cambia al elegir otro bloque. expf es el camino por defecto y __expf se verifica por separado en campos_gpu.json.

## Ejercicio 5

| version | modo | N | pasos | trabajadores | t_base_s | t_s | speedup | eficiencia |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| omp | 0 | 2048 | 200 | 1 | 0.144587 | 0.139086 | 1.03955 | 1.03955 |
| omp | 0 | 2048 | 200 | 2 | 0.144587 | 0.077276 | 1.87105 | 0.935523 |
| omp | 0 | 2048 | 200 | 4 | 0.144587 | 0.054374 | 2.65912 | 0.66478 |
| omp | 0 | 2048 | 200 | 6 | 0.144587 | 0.043734 | 3.30605 | 0.551009 |
| omp | 0 | 2048 | 200 | 8 | 0.144587 | 0.049061 | 2.94709 | 0.368386 |
| omp | 0 | 2048 | 200 | 12 | 0.144587 | 0.048043 | 3.00953 | 0.250794 |
| omp | 0 | 2048 | 200 | 16 | 0.144587 | 0.054696 | 2.64347 | 0.165217 |
| omp | 0 | 2048 | 200 | 24 | 0.144587 | 0.055797 | 2.5913 | 0.107971 |
| mpi | 0 | 2048 | 200 | 1 | 0.144587 | 0.146416 | 0.987508 | 0.987508 |
| mpi | 0 | 2048 | 200 | 2 | 0.144587 | 0.084007 | 1.72113 | 0.860565 |
| mpi | 0 | 2048 | 200 | 4 | 0.144587 | 0.058288 | 2.48056 | 0.620141 |
| mpi | 0 | 2048 | 200 | 6 | 0.144587 | 0.052844 | 2.73611 | 0.456018 |
| mpi | 0 | 2048 | 200 | 8 | 0.144587 | 0.050342 | 2.87209 | 0.359012 |
| mpi | 0 | 2048 | 200 | 12 | 0.144587 | 0.052178 | 2.77103 | 0.230919 |
| omp | 1 | 2048 | 50 | 1 | 2.03828 | 2.03259 | 1.0028 | 1.0028 |
| omp | 1 | 2048 | 50 | 2 | 2.03828 | 1.02237 | 1.99368 | 0.996838 |
| omp | 1 | 2048 | 50 | 4 | 2.03828 | 0.512086 | 3.98035 | 0.995087 |
| omp | 1 | 2048 | 50 | 6 | 2.03828 | 0.348893 | 5.84214 | 0.97369 |
| omp | 1 | 2048 | 50 | 8 | 2.03828 | 0.421425 | 4.83664 | 0.60458 |
| omp | 1 | 2048 | 50 | 12 | 2.03828 | 0.289879 | 7.03149 | 0.585957 |
| omp | 1 | 2048 | 50 | 16 | 2.03828 | 0.335046 | 6.08359 | 0.380224 |
| omp | 1 | 2048 | 50 | 24 | 2.03828 | 0.290756 | 7.01028 | 0.292095 |
| mpi | 1 | 2048 | 50 | 1 | 2.03828 | 2.0397 | 0.999304 | 0.999304 |
| mpi | 1 | 2048 | 50 | 2 | 2.03828 | 1.00715 | 2.02381 | 1.01191 |
| mpi | 1 | 2048 | 50 | 4 | 2.03828 | 0.509129 | 4.00347 | 1.00087 |
| mpi | 1 | 2048 | 50 | 6 | 2.03828 | 0.347533 | 5.865 | 0.9775 |
| mpi | 1 | 2048 | 50 | 8 | 2.03828 | 0.54723 | 3.72472 | 0.465591 |
| mpi | 1 | 2048 | 50 | 12 | 2.03828 | 0.396574 | 5.13972 | 0.42831 |

![Fuerte](fuerte.png)

![Eficiencia](eficiencia.png)

| version | modo | N | pasos | trabajadores | casillas_interiores_por_trabajador | t_s | eficiencia_debil |
| --- | --- | --- | --- | --- | --- | --- | --- |
| omp | 0 | 512 | 200 | 1 | 260100 | 0.006434 | 1 |
| mpi | 0 | 512 | 200 | 1 | 260100 | 0.00638 | 1 |
| omp | 0 | 724 | 200 | 2 | 260642 | 0.006383 | 1.00799 |
| mpi | 0 | 724 | 200 | 2 | 260642 | 0.006432 | 0.991915 |
| omp | 0 | 1024 | 200 | 4 | 261121 | 0.00644 | 0.999068 |
| mpi | 0 | 1024 | 200 | 4 | 261121 | 0.00799 | 0.798498 |
| omp | 0 | 1254 | 200 | 6 | 261251 | 0.006797 | 0.946594 |
| mpi | 0 | 1254 | 200 | 6 | 261251 | 0.013541 | 0.471162 |
| omp | 0 | 1448 | 200 | 8 | 261364 | 0.012925 | 0.497795 |
| mpi | 0 | 1448 | 200 | 8 | 261364 | 0.01422 | 0.448664 |
| omp | 0 | 1774 | 200 | 12 | 261665 | 0.014438 | 0.44563 |
| mpi | 0 | 1774 | 200 | 12 | 261665 | 0.019311 | 0.330382 |
| omp | 1 | 512 | 50 | 1 | 260100 | 0.126806 | 1 |
| mpi | 1 | 512 | 50 | 1 | 260100 | 0.126753 | 1 |
| omp | 1 | 724 | 50 | 2 | 260642 | 0.127626 | 0.993575 |
| mpi | 1 | 724 | 50 | 2 | 260642 | 0.133285 | 0.950992 |
| omp | 1 | 1024 | 50 | 4 | 261121 | 0.127932 | 0.991198 |
| mpi | 1 | 1024 | 50 | 4 | 261121 | 0.140206 | 0.904048 |
| omp | 1 | 1254 | 50 | 6 | 261251 | 0.130592 | 0.971009 |
| mpi | 1 | 1254 | 50 | 6 | 261251 | 0.129556 | 0.978365 |
| omp | 1 | 1448 | 50 | 8 | 261364 | 0.209965 | 0.603939 |
| mpi | 1 | 1448 | 50 | 8 | 261364 | 0.271799 | 0.466348 |
| omp | 1 | 1774 | 50 | 12 | 261665 | 0.218185 | 0.581186 |
| mpi | 1 | 1774 | 50 | 12 | 261665 | 0.277368 | 0.456985 |

![Débil](debil.png)

En débil N=round(512*sqrt(P)). Se publica el número de casillas interiores por trabajador. Al crecer N cambia también la relación con las cachés, y todos comparten la misma memoria física.

| modo | version | trabajadores | speedup | techo | ideal_menos_techo | techo_menos_programa | hardware_pct_del_hueco | programa_pct_del_hueco |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | omp | 24 | 2.5913 | 8.69867 | 15.3013 | 6.10736 | 71.4725 | 28.5275 |
| 0 | mpi | 12 | 2.77103 | 8.951 | 3.049 | 6.17997 | 33.0373 | 66.9627 |
| 1 | omp | 24 | 7.01028 | 8.69867 | 15.3013 | 1.68839 | 90.0623 | 9.9377 |
| 1 | mpi | 12 | 5.13972 | 8.951 | 3.049 | 3.81128 | 44.4443 | 55.5557 |

El techo de aritmética es una referencia empírica del hardware, no una cota matemática de cualquier programa. Las diferencias negativas, si aparecen, se conservan para mostrar esa limitación.

## Ejercicio 6

Se conserva el convenio declarado en el proyecto: 5 y 33 operaciones equivalentes por casilla, con 3 por exponencial y acumulación inicial desde cero. El código escalar escrito contiene 4 operaciones en modo 0 y 19 más cuatro exponenciales en modo 1; los GOP/s del convenio son una métrica equivalente y no un recuento de instrucciones de hardware.

Para coherencia de tráfico se incluyen lecturas de write-allocate en CPU: 12 bytes/casilla float y 24 double, techo CPU de la tríada contando 16 bytes/elemento. GPU usa 8 bytes/casilla y 12 bytes/elemento de la tríada. Es tráfico modelado bajo reutilización de filas, no contadores DRAM.

| plataforma | memoria_GB_s | calculo_GFLOP_s |
| --- | --- | --- |
| CPU | 34.76 | 844.019 |
| GPU | 336.37 | 10452.1 |

| nombre | plataforma | ops | bytes | version | trabajadores_o_hilos_bloque | gops |
| --- | --- | --- | --- | --- | --- | --- |
| CPU, modo 0 | CPU | 5 | 12 | omp | 6 | 12.9584 |
| CPU, modo 1 | CPU | 33 | 12 | omp | 12 | 23.4624 |
| GPU, modo 0 | GPU | 5 | 8 | gpu | 256 | 199.594 |
| GPU, modo 1 | GPU | 33 | 8 | gpu | 256 | 1297.18 |
| CPU, modo 0, double | CPU | 5 | 24 | sec_double | 1 | 6.598 |
| CPU, modo 0, secuencial float | CPU | 5 | 12 | sec_float | 1 | 13.5535 |

| punto | intensidad | GOP_s | techo_GOP_s | ancho_banda_efectivo_GB_s | porcentaje_del_techo | techo_limitante_del_modelo |
| --- | --- | --- | --- | --- | --- | --- |
| CPU, modo 0 | 0.416667 | 12.9584 | 14.4833 | 31.1001 | 89.471 | memoria |
| CPU, modo 1 | 2.75 | 23.4624 | 95.59 | 8.5318 | 24.5449 | memoria |
| GPU, modo 0 | 0.625 | 199.594 | 210.231 | 319.35 | 94.9401 | memoria |
| GPU, modo 1 | 4.125 | 1297.18 | 1387.53 | 314.469 | 93.4889 | memoria |
| CPU, modo 0, double | 0.208333 | 6.598 | 7.24167 | 31.6704 | 91.1117 | memoria |
| CPU, modo 0, secuencial float | 0.416667 | 13.5535 | 14.4833 | 32.5284 | 93.5801 | memoria |

![Roofline](roofline.png)

Razón bruta entre anchos de banda GPU/CPU: 9.677. Con el convenio físico usado aquí (12 bytes/casilla en CPU frente a 8 en GPU), la predicción para el cálculo sin transferencias es (BW_GPU/BW_CPU)*(12/8) = 14.515 veces. Contrastar con recomendacion.csv, que incluye transferencias. Los techos se miden con programas independientes y no se importan de una ficha técnica. La exponencial y las llamadas a biblioteca pueden limitar un punto por debajo de ambos techos.

## Ejercicio 7

| modo | N | ganador | mejor_cpu | cpu_s | gpu_s | ventaja_gpu_frente_mejor_cpu |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 32 | sec | sec | 3.9e-05 | 0.000365 | 0.106849 |
| 0 | 128 | omp | omp | 0.00036 | 0.000389 | 0.92545 |
| 0 | 512 | gpu | omp | 0.001288 | 0.001148 | 1.12195 |
| 0 | 1024 | omp | omp | 0.005012 | 0.006517 | 0.769066 |
| 0 | 2048 | gpu | omp | 0.048741 | 0.025721 | 1.89499 |
| 0 | 4096 | gpu | omp | 1.0801 | 0.10105 | 10.6888 |
| 0 | 8192 | gpu | sec | 4.98249 | 0.405831 | 12.2773 |
| 1 | 32 | gpu | omp | 0.000133 | 0.000108 | 1.23148 |
| 1 | 128 | gpu | omp | 0.001421 | 0.000135 | 10.5259 |
| 1 | 512 | gpu | omp | 0.017604 | 0.000601 | 29.2912 |
| 1 | 1024 | gpu | omp | 0.071758 | 0.00237 | 30.2776 |
| 1 | 2048 | gpu | omp | 0.288126 | 0.009523 | 30.2558 |
| 1 | 4096 | gpu | omp | 1.23944 | 0.038288 | 32.3716 |
| 1 | 8192 | gpu | omp | 4.71714 | 0.154624 | 30.5071 |

![Cuatro versiones](comparacion.png)

El ganador se elige entre cuatro versiones verificadas. El número de trabajadores de cada modo se elige en el barrido fuerte de N=2048 y se conserva para el barrido de tamaños. No es una búsqueda exhaustiva del óptimo por N. Las discrepancias y los cruces son resultados del equipo y de estas cargas.

En modo 0 el cruce observado no es monótono: la GPU gana en N=512, OpenMP vuelve a ganar en N=1024, y la GPU gana en los tres tamaños medidos desde N=2048. No se debe resumir como un único umbral a partir de 512. En modo 1 la GPU gana en todos los tamaños medidos, incluido N=32, bajo el alcance del cronómetro descrito al principio.

## Archivos de evidencia

Compute Sanitizer completó 16 comprobaciones sin errores: memcheck con detección de fugas e initcheck, modos 0 y 1, binarios expf y __expf, N=65 y N=1025, 9 pasos y bloques de 32×8. Son tamaños con bloques incompletos. Los registros están en sanitizer.json, registros.jsonl y los nuevos archivos memcheck/initcheck. El fallo inicial se resolvió reuniendo las bibliotecas y los ejecutables auxiliares separados por el paquete de Ubuntu; no fue necesario actualizar CUDA ni el controlador. Se conservan los intentos fallidos y el diagnóstico en diagnostico_sanitizer/DIAGNOSTICO.md. Un control separado confirmó que la herramienta detecta una escritura fuera de límites y una lectura sin inicializar. Los tiempos instrumentados no se usan para medir rendimiento. La comprobación numérica de campos completos se conserva por separado.

registros.jsonl conserva comandos, fechas UTC, códigos de salida, stdout y stderr. medidas.csv contiene las salidas numéricas y las tablas derivadas se regeneran con analizar_campana.py. Los binarios y campos grandes se conservan en el directorio remoto indicado en los registros. Este material proporciona las medidas para preparar el PDF y las conclusiones del equipo.
