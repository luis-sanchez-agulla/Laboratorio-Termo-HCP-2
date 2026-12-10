# Ejercicio 6 — ¿Limitado por memoria o por cálculo? El diagrama roofline

Borrador para pegar y reescribir con vuestras palabras en la memoria (apartado 6, "Discusión"). Máquina: Intel Core i7-12650H (16 procesadores lógicos) + NVIDIA GeForce RTX 3060 Laptop (6 GB). Todo en `float` salvo donde se indica.

## 1. La cuenta a mano: operaciones y bytes por casilla

**Operaciones.** Partimos de `heat_fila` en `heat.c` y usamos el convenio de "acumulador que empieza en cero" (cada combinación con el acumulador cuenta como una operación, aunque la primera sea trivial):

- **Modo 0** (`dst[j] = 0.25*(arr[j]+aba[j]+cen[j-1]+cen[j+1])`): 4 sumas con el acumulador + 1 multiplicación por 0.25 = **5 operaciones**. Coincide exactamente con la tabla del apartado IV.
- **Modo 1** (conductividad variable): por cada uno de los 4 vecinos, `conductividad()` hace 1 resta y 1 multiplicación (la negación del exponente la fundimos en la multiplicación) = 2 operaciones × 4 = 8. El numerador acumula 4 productos con 4 sumas = 8. El denominador acumula 4 sumas = 4. Más 1 división final = 1. Total aritmética "normal" = 8+8+4+1 = 21. Declaramos que cada llamada a `expf` cuesta **3 operaciones equivalentes** (del orden de un polinomio de aproximación de grado bajo): 21 + 4×3 = **33 operaciones**, muy cerca de las "unas 35" del apartado IV.

**Bytes.** Aquí es donde hay que razonar qué vecinos están ya en caché (apartado V.B del enunciado). `jacobi_seq`/`jacobi_omp` recorren las filas en orden `i = 1..N-2`, y en cada paso de tiempo la fila `k` se usa tres veces seguidas: como `aba` en la iteración `i=k-1`, como `cen` en `i=k` y como `arr` en `i=k+1`. Esas tres iteraciones son consecutivas, así que la fila entera (hasta 8192×4 = 32 KB para el mayor N que medimos) sigue en la caché L2 cuando se reutiliza: **solo se trae de memoria una vez**, no tres. Dentro de la misma fila, `cen[j-1]` y `cen[j+1]` están en la misma línea de caché que el resto de la fila, así que tampoco añaden tráfico nuevo. Por casilla quedan entonces **4 bytes leídos de la malla vieja + 4 bytes escritos en la nueva = 8 bytes**, igual que en el ejemplo resuelto del vector. Esto no cambia entre modos (el enunciado lo dice explícitamente: "el modo 1 hace exactamente los mismos accesos a memoria que el modo 0"), así que las intensidades son:

| Modo | Operaciones | Bytes | Intensidad |
|---|---:|---:|---:|
| 0 | 5 | 8 | 0,625 op/byte |
| 1 | 33 | 8 | 4,125 op/byte |
| 0, en `double` | 5 | 16 | 0,3125 op/byte |

## 2. Los cuatro techos, medidos

| Techo | Valor | Cómo se ha medido |
|---|---:|---|
| Memoria, CPU | **23,3 GB/s** | `Lab2_omp 8192 20 0 16 5` (modo 0, el más memory-bound), bytes/casilla × casillas × pasos ÷ tiempo mínimo |
| Memoria, GPU | **262,4 GB/s** | `Lab2_ej4 8192 20 0 32 8 5`, mismo cálculo con el tiempo de **solo el kernel** (sin subida ni bajada) |
| Cálculo, CPU | **166,7 GFLOP/s** | `Lab2_techo_cpu.c`: 8 acumuladores independientes por hilo, solo registros, barrido de 1 a 16 hilos; el máximo sale con **14 hilos** |
| Cálculo, GPU | **≈8 000 GFLOP/s** (sostenido) | `Lab2_techo_gpu.cu`, mismo bucle en un kernel; ver nota de turbo abajo |

**Nota sobre el techo de la GPU.** Con pocas iteraciones (menos de un segundo de kernel) medimos picos de hasta 10 150 GFLOP/s; alargando el kernel a 8-20 s el rendimiento baja de forma estable a unos 7 700-8 000 GFLOP/s. Es la GPU del portátil bajando de la frecuencia turbo a su régimen térmico sostenido. Como nuestras ejecuciones de Jacobi tampoco son instantáneas, nos quedamos con el valor **sostenido** (8 000 GFLOP/s) como techo honesto, y lo decimos así en vez de quedarnos con el pico más vistoso.

## 3. El diagrama

Ver `Lab2_ej6_roofline.png`. Seis puntos: CPU y GPU en modo 0 y modo 1, más CPU modo 0 en `double`.

| Punto | Intensidad | Medido | De dónde sale |
|---|---:|---:|---|
| CPU, modo 0 | 0,625 | 14,57 GOP/s | `Lab2_omp 8192 20 0 16 5` |
| CPU, modo 1 | 4,125 | 14,15 GOP/s | `Lab2_omp 8192 5 1 16 5` |
| CPU, modo 0, `double` | 0,3125 | 5,88 GOP/s | `Lab2_ej1_double 4096 200 0 5` |
| GPU, modo 0 | 0,625 | 164,0 GOP/s | `Lab2_ej4 8192 20 0 32 8 5` (solo kernel) |
| GPU, modo 1 | 4,125 | 1 065,8 GOP/s | `Lab2_ej4 8192 20 1 32 8 5` (solo kernel) |

## 4. El diagnóstico, punto a punto

- **CPU modo 0, GPU modo 0, GPU modo 1: limitados por memoria.** Los tres caen prácticamente encima de la rampa de su plataforma. Para el modo 1 en GPU lo comprobamos con el propio modelo: si fuera memoria pura, se esperarían `4,125 × 262,4 GB/s ≈ 1 082 GOP/s`; medimos 1 066 GOP/s, un 1,5 % de diferencia. La GPU tiene tantos hilos en vuelo que esconde el coste de las cuatro `expf` por casilla detrás de la espera a memoria, así que el modo 1 se comporta en la GPU como si fuera pura aritmética barata.

- **CPU modo 1: NO está limitado por memoria ni por el techo de cálculo que hemos medido.** Si fuera memoria, con la misma cuenta saldrían `4,125 × 23,3 GB/s ≈ 96 GOP/s`; medimos solo 14,15 GOP/s, prácticamente lo mismo que el modo 0. Tampoco lo explica el techo de cálculo (166,7 GFLOP/s): está más de un orden de magnitud por debajo. Es el caso de "otra cosa" que avisa el enunciado: el banco de techo de cálculo solo hace multiplicaciones y sumas sobre registros, y no mide el coste de llamar a `expf` de la biblioteca matemática. El verdadero cuello de botella del modo 1 en la CPU es el rendimiento de esa función, no el ancho de banda ni la aritmética pura. A diferencia de la GPU, la CPU no tiene miles de hilos con los que tapar esa latencia detrás de la espera a memoria.

## 5. La consecuencia práctica

- **Modo 0 (en ambas plataformas):** está pegado al suelo de memoria. Ni vectorizar más la CPU ni añadir más núcleos de cálculo a la GPU sirve de nada: hay que mover menos bytes (por ejemplo, fusionar las dos mallas en una sola pasada, o bajar a `float16` si la precisión lo permitiera) o aceptar el techo.
- **Modo 1 en GPU:** también está limitado por memoria, así que las mismas optimizaciones de modo 0 aplican, con el beneficio añadido de que la aritmética extra ya viene gratis (se esconde detrás de la memoria).
- **Modo 1 en CPU:** aquí sí hay margen real: la ganancia no vendrá de tocar memoria (ya sobra ancho de banda para lo que se usa) sino de acelerar `expf`, por ejemplo con una aproximación vectorizada de la exponencial (hay bibliotecas y intrínsecos de SIMD para esto) o aceptando menos precisión en la aproximación.

## 6. El cambio de precisión, visto en el diagrama

Pasar de `double` a `float` dobla la intensidad aritmética del modo 0 secuencial (de 0,3125 a 0,625 op/byte, porque los bytes por casilla bajan de 16 a 8 y las operaciones no cambian). El punto se desplaza a la derecha, siguiendo la misma rampa de memoria (ambos siguen siendo memory-bound con una sola hebra).

El modelo predice el cociente de tiempos a partir del ancho de banda realmente conseguido en cada ejecución: `2 × BW_float / BW_double = 2 × 17,0 / 18,8 = 1,81`. Medido: `t_double / t_float = 2,852732 / 1,575440 = 1,81`. Coincide prácticamente exacto. El diagrama **sí** predice el cociente de tiempos del Ejercicio 1.

## 7. La predicción: ventaja de la GPU en modo 0

Razón de anchos de banda medidos: `BW_GPU / BW_CPU = 262,4 / 23,3 = 11,26×`. Como el modo 0 es memory-bound en las dos plataformas y con la misma intensidad, la ventaja de la GPU debería ser esa misma razón. Medido: `GOP/s_GPU / GOP/s_CPU = 164,0 / 14,57 = 11,26×`. Coincide exactamente, y tiene que coincidir por construcción: al ser ambos puntos memory-bound con la misma intensidad `I`, el rendimiento de cada uno es `I × BW` de su plataforma, así que el cociente de rendimientos es, por álgebra, el cociente de anchos de banda. La predicción no es una coincidencia afortunada: es la definición misma de estar en la rampa de memoria.

## Qué falta por montar (fuera de este documento)

- Las tablas y figuras de los Ejercicios 1 a 5 (referencia secuencial, verificación, MPI, CUDA, escalabilidad), que este ejercicio da por hechas.
- El Ejercicio 7 (comparación honesta y conclusión), que se apoya en este diagrama pero necesita además la gráfica conjunta de las cuatro versiones.
