# Ejercicio 6 — ¿Limitado por memoria o por cálculo? El diagrama roofline

Borrador para pegar y reescribir con vuestras palabras en la memoria. Máquina: Intel Core i7-12650H (16 procesadores lógicos) + NVIDIA GeForce RTX 3060 Laptop (6 GB). Todo en `float` salvo donde se indica.

Los huecos **[ ]** son medidas que hay que tomar en la máquina de medida con los programas nuevos (`Lab2_stream_cpu`, `Lab2_stream_gpu` y `Lab2_techo_cpu` corregido). Hasta tenerlas, el diagrama y los apartados 4, 6 y 7 no están cerrados.

## 1. La cuenta a mano: operaciones y bytes por casilla

**Operaciones.** Partimos de `heat_fila` en `heat.c` y usamos el convenio de "acumulador que empieza en cero" (cada combinación con el acumulador cuenta como una operación, aunque la primera sea trivial):

- **Modo 0** (`dst[j] = 0.25*(arr[j]+aba[j]+cen[j-1]+cen[j+1])`): 4 sumas con el acumulador + 1 multiplicación por 0,25 = **5 operaciones**. Coincide con la tabla del apartado IV.
- **Modo 1** (conductividad variable): por cada uno de los 4 vecinos, `conductividad()` hace 1 resta y 1 multiplicación (la negación del exponente la fundimos en la multiplicación) = 2 operaciones × 4 = 8. El numerador acumula 4 productos con 4 sumas = 8. El denominador acumula 4 sumas = 4. Más 1 división final = 1. Total de aritmética "normal" = 8 + 8 + 4 + 1 = 21. Declaramos que cada llamada a `expf` cuesta **3 operaciones equivalentes** (del orden de un polinomio de aproximación de grado bajo): 21 + 4 × 3 = **33 operaciones**, muy cerca de las "unas 35" del apartado IV. Si se contara la exponencial como 10 operaciones, el punto se movería a la derecha, pero el diagnóstico no cambiaría, y eso también lo decimos.

**Bytes.** Aquí hay que razonar qué vecinos están ya en caché (apartado V.B). `jacobi_seq`/`jacobi_omp` recorren las filas en orden `i = 1..N-2`, y en cada paso de tiempo la fila `k` se usa tres veces seguidas: como `aba` en `i = k-1`, como `cen` en `i = k` y como `arr` en `i = k+1`. Esas tres iteraciones son consecutivas, así que la fila entera (hasta 8 192 × 4 = 32 KB para el mayor N) sigue en la caché L2 cuando se reutiliza: **se trae de memoria una sola vez**, no tres. `cen[j-1]` y `cen[j+1]` están en la misma línea de caché que el resto de la fila, así que tampoco añaden tráfico. Por casilla quedan **4 bytes leídos de la malla vieja + 4 bytes escritos en la nueva = 8 bytes**.

**Convenio declarado:** no contamos la lectura previa de la línea que el procesador hace antes de escribir en ella (*write-allocate*), igual que el ejemplo resuelto del apartado V.G. Con ella serían 12 bytes por casilla en la CPU. En la GPU no existe esa lectura previa. El modo 1 hace exactamente los mismos accesos que el modo 0, así que los bytes no cambian entre modos:

| Modo | Operaciones | Bytes | Intensidad |
|---|---:|---:|---:|
| 0 | 5 | 8 | 0,625 op/byte |
| 1 | 33 | 8 | 4,125 op/byte |
| 0, en `double` | 5 | 16 | 0,3125 op/byte |

## 2. Los cuatro techos, medidos con programas independientes

Los techos de memoria se miden con una triada al estilo STREAM (`a[i] = b[i] + s·c[i]`, 12 bytes por elemento), **no** con los tiempos del propio Jacobi. Si se sacaran del Jacobi, el punto del modo 0 caería sobre la rampa por construcción, y la predicción del apartado 7 no comprobaría nada.

| Techo | Valor | Cómo se ha medido |
|---|---:|---|
| Memoria, CPU | **[ ] GB/s** | `Lab2_stream_cpu <hilos>`, 3 vectores de 64 M floats (768 MB, unas 30 veces la L3), el mayor al barrer de 1 a 16 hilos |
| Memoria, GPU | **[ ] GB/s** | `Lab2_stream_gpu`, la misma triada en la memoria de la GPU (sin transferencias) |
| Cálculo, CPU | **[ ] GFLOP/s** | `Lab2_techo_cpu` con 64 acumuladores por hilo, solo registros, el mayor al barrer de 1 a 16 hilos |
| Cálculo, GPU | **≈8 000 GFLOP/s** (sostenido) | `Lab2_techo_gpu`, mismo bucle en un kernel; ver la nota del turbo |

**Una sorpresa que conviene contar (sirve para el Ej. 7).** La primera versión del techo de cálculo de la CPU llevaba 8 acumuladores y daba 166,7 GFLOP/s. Mirando el ensamblador vimos que el compilador metía los 8 floats en **un único registro AVX**: era una sola cadena de FMA, y cada FMA esperaba a que acabara el anterior. Estábamos midiendo la *latencia* del FMA (unos 4 ciclos), no su rendimiento. Con 64 acumuladores (8 registros independientes, los que hacen falta para llenar las dos unidades de FMA: 4 ciclos × 2 unidades) el mismo hilo pasa de unos 10 a unos 87 GFLOP/s. El techo de cálculo real de la CPU es del orden de **[ ]**, unas **[ ]** veces el que teníamos.

**Nota sobre el techo de la GPU.** Con pocas iteraciones (menos de un segundo de kernel) medimos picos de hasta 10 150 GFLOP/s; alargando el kernel a 8-20 s el rendimiento baja de forma estable a unos 7 700-8 000 GFLOP/s. Es la GPU del portátil bajando de la frecuencia turbo a su régimen térmico sostenido. Como nuestras ejecuciones de Jacobi tampoco son instantáneas, nos quedamos con el valor **sostenido** (8 000 GFLOP/s) como techo honesto. La GPU no tuvo el problema de las cadenas de la CPU: miles de hebras en vuelo tapan la latencia del FMA.

## 3. El diagrama

Ver `Lab2_ej6_roofline.png`, generado por `Lab2_ej6_roofline.py` con los techos del apartado 2. Antes de dibujar, el script comprueba que ningún punto quede por encima de su techo.

| Punto | Intensidad | Medido | Ancho de banda deducido (8 bytes por casilla) | De dónde sale |
|---|---:|---:|---:|---|
| CPU, modo 0 | 0,625 | 14,57 GOP/s | 23,3 GB/s | `Lab2_omp 8192 20 0 16 5` |
| CPU, modo 1 | 4,125 | 14,15 GOP/s | 3,4 GB/s | `Lab2_omp 8192 5 1 16 5` |
| CPU, modo 0, `double` | 0,3125 | 5,88 GOP/s | 18,8 GB/s | `Lab2_ej1_double 4096 200 0 5` |
| GPU, modo 0 | 0,625 | 164,0 GOP/s | 262,4 GB/s | `Lab2_ej4 8192 20 0 32 8 5` (solo kernel) |
| GPU, modo 1 | 4,125 | 1 065,8 GOP/s | 258,4 GB/s | `Lab2_ej4 8192 20 1 32 8 5` (solo kernel) |

**Coherencia (lo que nos señaló el profesor en el Lab 1):** ningún ancho de banda deducido puede superar el techo medido de su plataforma. CPU: 23,3 GB/s (o 35 GB/s contando el *write-allocate*) frente a **[ ]** GB/s. GPU: 262,4 GB/s frente a **[ ]** GB/s. [Comprobar al tener los techos; si alguno sale por encima, es un error de cuenta o de medida y hay que corregirlo, no justificarlo.]

## 4. El diagnóstico, punto a punto

- **GPU, modo 0 y modo 1: limitados por memoria.** Los dos deducen casi el mismo ancho de banda (262 y 258 GB/s), un **[ ] %** del techo de la triada. Que el modo 1, con 6,6 veces más aritmética, vaya al mismo ancho de banda que el modo 0 es la prueba: la GPU tiene tantas hebras en vuelo que esconde las cuatro `expf` por casilla detrás de la espera a memoria.

- **CPU, modo 0: limitado por memoria**, al **[ ] %** del techo de la triada. [Si queda claramente por debajo: lo que falta hasta el techo es lo que pone nuestro programa (una región paralela por paso, la barrera implícita al final de cada `parallel for`…), no la máquina.]

- **CPU, modo 1: NO está limitado ni por memoria ni por cálculo.** Usa solo 3,4 GB/s, muy lejos del techo de memoria, y 14 GOP/s, lejos también del techo de cálculo, que ahora es de **[ ]** GFLOP/s y lo deja todavía más lejos que antes. Es el caso de "otra cosa" que avisa el enunciado: el techo de cálculo se mide con multiplicaciones y sumas vectoriales sobre registros, y la `expf` de la biblioteca matemática se llama casilla a casilla sin vectorizar. El freno es el coste de esa función. A diferencia de la GPU, la CPU no tiene miles de hebras con las que tapar esa espera.

## 5. La consecuencia práctica

- **Modo 0 (en las dos plataformas):** está sobre la rampa de memoria. Vectorizar más o añadir núcleos de cálculo no sirve de nada: hay que mover menos bytes (por ejemplo, hacer varios pasos de tiempo por bloque de filas mientras están en caché, o usar *streaming stores* para ahorrar el *write-allocate* en la CPU) o aceptar el techo.
- **Modo 1 en la GPU:** también está limitado por memoria, así que valen las mismas optimizaciones que en el modo 0. Optimizar la aritmética (por ejemplo, pasar a `__expf`) apenas cambiaría el tiempo y sí la precisión.
- **Modo 1 en la CPU:** aquí sí hay margen real, y no en la memoria (sobra ancho de banda) sino en la exponencial: una versión vectorizada de `expf` (con `-ffast-math`, la biblioteca vectorial de glibc o intrínsecos SIMD) acercaría el punto a la rampa. Es la única optimización de aritmética que tiene sentido en todo el diagrama.

## 6. El cambio de precisión, visto en el diagrama

Pasar de `double` a `float` dobla la intensidad aritmética del modo 0 (de 0,3125 a 0,625 op/byte), porque los bytes por casilla bajan de 16 a 8 y las operaciones no cambian. El punto se desplaza a la derecha **sobre la misma rampa**.

**La predicción, hecha antes de mirar el cociente:** si el programa está limitado por memoria, a igual ancho de banda el tiempo es proporcional a los bytes, así que `t_double / t_float` debería ser **2**.

**Lo medido:** `t_double / t_float = 2,852732 / 1,575440 = 1,81` (N = 4 096, secuencial). [Añadir los cocientes de N = 2 048 y 8 192 de la tabla del Ej. 1.]

**Por qué sale algo menos de 2 (explicación probable, no medida):** la versión secuencial usa un solo núcleo, y un núcleo solo no llega al techo de memoria de la máquina: su ancho de banda lo limita cuántos fallos de caché puede tener pendientes a la vez. Con eso, la versión en `double` consigue algo más de ancho de banda (18,8 GB/s) que la de `float` (17,0 GB/s), porque cada acceso trae el doble de datos útiles con el mismo número de instrucciones. El diagrama acierta la dirección y el orden de magnitud (un factor cercano a 2), y la diferencia entre 2 y 1,81 nos dice que con un hilo no estamos del todo sobre la rampa de la máquina, sino por debajo.

## 7. La predicción: ventaja de la GPU en modo 0

**Predicción, con los techos medidos aparte:** como el modo 0 está limitado por memoria en las dos plataformas y con la misma intensidad, la ventaja de la GPU debería ser la razón entre sus anchos de banda: `BW_GPU / BW_CPU = [ ] / [ ] = [ ]×`.

**Medido:** `GOP/s_GPU / GOP/s_CPU = 164,0 / 14,57 = 11,26×` (solo kernel). Contando las transferencias, la ventaja que paga el usuario es **[ ]×** (Ej. 4).

[Contraste: si las dos razones coinciden, la predicción funciona; si no, la diferencia es lo que cada versión se queda por debajo de su techo: la GPU está al [ ] % del suyo y la CPU al [ ] %.]

## Qué falta por montar (fuera de este documento)

- Medir los tres techos nuevos y rellenar los huecos.
- Las tablas y figuras de los Ejercicios 1 a 5, que este ejercicio da por hechas.
- El Ejercicio 7, que se apoya en este diagrama y necesita además la gráfica conjunta de las cuatro versiones. La sorpresa del techo de la CPU (apartado 2) es uno de los "resultados que no nos favorecen" que pide.
