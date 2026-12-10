# Ejercicio 7 — La comparación honesta y la conclusión razonada

Borrador para pegar y reescribir con vuestras palabras en la memoria. Los huecos **[ ]** se rellenan con la salida de `Lab2_ej7_comparacion.py` y con las tablas de los ejercicios 3 a 6, todas medidas en la misma máquina. Las cifras que ya aparecen salen de `Lab2_ej6_analisis.md`: comprobad que siguen valiendo después de repetir las medidas en la máquina de medida.

**Un aviso antes de nada:** las conclusiones que siguen son las que *esperamos* por el roofline. Si al medir sale otra cosa, se cambia la conclusión, no los datos. Para eso existe el apartado 3.

## 1. La gráfica que lo junta todo

Figura `Lab2_ej7_comparacion.png`, generada con:

```
python3 Lab2_ej7_comparacion.py --N 512 1024 2048 4096 8192 --pasos0 [ ] --pasos1 [ ] \
    --hilos [mejor del Ej. 5] --procs [mejor del Ej. 5] --reps 5 --agrega mediana
```

- **Lo que se mide:** las cuatro versiones con el mismo número de pasos, en la misma máquina y verificadas con su firma contra la secuencial. Una versión que no verifica no entra en la gráfica.
- **El tiempo de la GPU:** es el **total**, con subida, kernel y bajada. El tiempo de solo el kernel se dibuja aparte, discontinuo, para que se vea cuánto se lleva el bus, pero no se usa para decidir.
- **Por qué esos hilos y procesos:** OpenMP y MPI usan el mejor número de trabajadores del Ej. 5 para cada tamaño. [Indicar cuál y por qué; si el mejor cambia con N, decirlo.]

## 2. La recomendación

Pie de la tabla en la memoria: *Qué camino elegiríamos según el tamaño de la malla y el modo, a partir de la tabla «la más rápida» que imprime `Lab2_ej7_comparacion.py`.*

| Tamaño de malla | Modo 0 (media lisa, limitado por memoria) | Modo 1 (con exponencial) | Depende de |
|---|---|---|---|
| Pequeña (N ≤ [ ]) | [secuencial u OpenMP]: la malla cabe en caché y el coste fijo de lanzar hilos, procesos o kernels pesa más que el cálculo | [ ] | el coste de arranque de cada tecnología frente a un cálculo de milisegundos |
| Media ([ ] < N ≤ [ ]) | [ ] | [GPU, si el cruce del Ej. 4 está por debajo] | el punto de cruce del Ej. 4: si la malla se sube y se baja una sola vez para muchos pasos, la transferencia se amortiza antes |
| Grande (N > [ ]) | GPU con transferencias, [ ] veces más rápida que la mejor CPU | GPU con mucha diferencia: [ ] veces | que la malla quepa en la memoria de la GPU (6 GB: hasta N ≈ 27 000 en float con dos mallas) y que haya bastantes pasos para amortizar el viaje |

**Por qué, con el roofline (Ej. 6):**
- **Modo 0:** en las dos plataformas manda el ancho de banda de memoria, así que la ventaja de la GPU no puede ser mayor que la razón entre sus techos de memoria, [ ] veces. OpenMP y MPI apenas mejoran a la secuencial, porque repartir el cálculo no reparte el ancho de banda.
- **Modo 1:** en la GPU la exponencial sale casi gratis, escondida detrás de la memoria (1 065,8 GOP/s, al mismo ancho de banda que el modo 0). En la CPU la `expf` de la biblioteca frena tanto que se queda en 14 GOP/s. Por eso la ventaja de la GPU es aquí mucho mayor que en el modo 0: con solo el kernel, 1 065,8 / 14,15 ≈ 75 veces [comprobar con las medidas nuevas].
- **MPI frente a OpenMP en una sola máquina:** MPI paga en cada paso el intercambio de halos (la fracción de comunicación del Ej. 3: [ ] % con 8 procesos y N = 2 048) sin ganar nada a cambio, porque todos los procesos comparten la misma memoria. MPI tendría sentido con varias máquinas, cada una con su ancho de banda.

## 3. Lo que no nos favorece

Hay que dar al menos dos. Candidatos, de los que ya tenemos datos o que sabemos que van a aparecer:

1. **Nuestro primer techo de cálculo de la CPU estaba mal.** Con 8 acumuladores, el compilador los metía en un solo registro AVX y medíamos la latencia del FMA: 166,7 GFLOP/s. Con 64 sale unas 8 veces más. Si no lo hubiéramos revisado, el roofline habría dicho que el modo 1 de la CPU estaba cerca de su techo de cálculo, que es falso. Lo contamos porque es exactamente el tipo de error que un diagrama bonito esconde.
2. **El cambio a float no da el factor 2 que predice el modelo.** En la versión secuencial sale 1,81 con N = 4 096 [y [ ] / [ ] con N = 2 048 / 8 192]. Con un solo núcleo no se llega al techo de memoria de la máquina, así que el programa no está del todo limitado por el ancho de banda y el modelo simple se queda largo.
3. **La GPU pierde con mallas pequeñas.** Hasta N = [ ], subir y bajar la malla cuesta más que todo el cálculo en la CPU: la transferencia es el [ ] % del tiempo total de la GPU con N = 512 (Ej. 4). Mirando solo el kernel, la GPU ganaría en todos los tamaños, y esa sería la conclusión equivocada.
4. **[Si se confirma] OpenMP apenas escala en el modo 0:** speedup de [ ] con [ ] hilos (Ej. 5). No es un fallo del programa: el techo de memoria lo alcanzan pocos núcleos y el resto espera a la memoria.
5. **[Si se confirma] MPI con muchos procesos es más lento que con menos:** con [ ] procesos y N = 2 048, el [ ] % del tiempo se va en comunicación, y añadir procesos empeora el tiempo.

[Escoged los dos o tres que más os sorprendieran y explicadlos con vuestros números. El enunciado penaliza esconder un resultado raro y puntúa explicarlo.]

## 4. La autocrítica de la comparación

¿Es justa? En lo esencial sí, y por tres razones:
- las cuatro versiones calculan lo mismo y lo demuestran con la firma, y en el caso de OpenMP y MPI, casilla a casilla;
- todas se miden en la misma máquina, con las mismas opciones de optimización (`-O3 -march=native` en la CPU y `-O3` en la GPU) y en la misma precisión;
- la GPU se compara con transferencias.

Pero no todas las versiones han recibido el mismo esfuerzo de optimización, y hay que declararlo:

| Versión | Qué se ha optimizado | Qué no se ha hecho |
|---|---|---|
| Secuencial | nada a propósito: tiene que ser obviamente correcta | vectorizar la exponencial; recorrer la malla por bloques para reutilizar la caché |
| OpenMP | reparto estático de filas, un `parallel for` por paso | región paralela persistente (en el Lab 1 ganamos poco con ella); afinidad de hilos [indicar si se usó `OMP_PROC_BIND`]; vectorizar la exponencial |
| MPI | reparto equilibrado, `MPI_Sendrecv`, sin interbloqueo posible | solapar cálculo y comunicación (el reto del Ej. 3) [indicar si se hizo y qué dio] |
| CUDA | geometría del bloque elegida midiendo (Ej. 4), las iteraciones enteras en la GPU | memoria compartida con *tiling*; varios pasos por lanzamiento; transferencias asíncronas con memoria fijada |

- **Hacia qué lado inclina la balanza:** la GPU y la CPU han recibido un esfuerzo parecido, y lo poco que falta en la GPU (*tiling*) apenas cambiaría el modo 0, que ya está al [ ] % de su techo de memoria. En cambio, la falta de una exponencial vectorizada **perjudica a la CPU en el modo 1**: con ella, la ventaja de la GPU en el modo 1 sería menor que la medida. Lo decimos para que nadie lea esos [ ] veces como la diferencia entre las dos plataformas.
- **La exponencial de la GPU:** la versión medida usa [`expf` / `__expf`] (Ej. 4). [Si es `expf`: la comparación es justa en precisión. Si es `__expf`: la GPU calcula con menos precisión que la CPU, con una diferencia de [ ] grados en el campo, y hay que decirlo.]

## 5. La afirmación de portada

Una sola frase que un lector con todos nuestros datos delante firmaría igual. Propuesta, para ajustar con los números finales:

> *En nuestra máquina, la GPU es el camino para mallas a partir de N ≈ [ ], con [ ] veces menos tiempo que la mejor versión de CPU en el modo 0 y [ ] veces en el modo 1; por debajo de ese tamaño, la transferencia se come la ventaja, y en la CPU ni OpenMP ni MPI pasan de [ ] veces en el modo 0, porque el problema está limitado por el ancho de banda de memoria.*

La prueba de honestidad (apartado 8.2.4):
- **Base correcta:** todos los speedups son frente a la secuencial en float.
- **No solo el tamaño favorable:** la frase dice dónde gana la GPU y dónde no.
- **No solo el kernel:** las cifras de la GPU incluyen las transferencias.
- **Mismo esfuerzo:** la tabla del apartado 4 declara lo que falta en cada versión.
