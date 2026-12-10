# TermoHPC II

Implementaciones secuencial, OpenMP, MPI y CUDA de la difusión de calor en precisión simple, con referencia recompilable en doble precisión.

## Resultados en server-ia

La campaña del 10 de diciembre de 2026 se guarda en `resultados/server-ia_20261210/`. `RESULTADOS.md` reúne las tablas y figuras para preparar la memoria. Los registros originales, la ficha del equipo y los hashes de las fuentes acompañan a los datos.

Los borradores `Lab2_ej6_analisis.md`, `Lab2_ej7_conclusion.md` y la imagen antigua `Lab2_ej6_roofline.png` de la raíz pertenecen al equipo de los autores originales. Para las cifras de server-ia se usan los archivos de la carpeta de resultados.

`fuentes_sha256.json` conserva los hashes de los bytes copiados al servidor. `fuentes_sha256_lf.json` permite comprobar el mismo contenido normalizando CRLF a LF, porque Git puede convertir los finales de línea al clonar en otro sistema.

## Compilación y ejecución

En server-ia hay CUDA Toolkit 12.0, GCC 13.3 y GCC/G++ 12. El compilador anfitrión de CUDA se fija a G++ 12, compatible con ese toolkit. La GPU es una RTX 3060, arquitectura SM 8.6.

```bash
make -j4 all
python3 Lab2_ej2_verifica.py --omitir-compilacion
python3 -u ejecutar_campana.py --salida resultados/nueva_campana
python3 validar_gpu.py --salida resultados/nueva_campana
python3 analizar_campana.py resultados/nueva_campana
```

La campaña usa NumPy y el análisis requiere Matplotlib. Para otra GPU se puede sobrescribir `NVFLAGS`, y para otra versión de CUDA, `NVCC_CCBIN`. Las opciones exactas quedan en el Makefile.

`validar_gpu.py` ejecuta 16 comprobaciones con memcheck (incluidas fugas) e initcheck: dos modos, versiones expf y __expf y tamaños 65 y 1025 con bloques incompletos. Después añade tres ensayos largos de aritmética GPU. La opción `--solo-sanitizer` permite repetir únicamente las comprobaciones de memoria. Exige código de salida cero y `ERROR SUMMARY: 0 errors`; devuelve un error si alguna prueba no pasa.

En Ubuntu, las bibliotecas de Compute Sanitizer están separadas de sus ejecutables auxiliares. `--injection-path` necesita encontrar ambos en la misma carpeta. El script los reúne mediante enlaces en una carpeta temporal del usuario, sin cambiar la instalación del sistema. Con ello pasaron las 16 comprobaciones en server-ia. El diagnóstico y los controles con errores deliberados están en `resultados/server-ia_20261210/diagnostico_sanitizer/`, y el resumen de las comprobaciones reales está en `sanitizer.json` dentro de la carpeta de resultados. Los intentos fallidos originales se conservan.

`ejecutar_campana.py` conserva cada comando completado en `registros.jsonl`. Si se interrumpe, la misma orden reanuda la campaña y comprueba que las fuentes coinciden con el manifiesto original. Las llamadas a MPI y las versiones de CPU/GPU se ejecutan de forma sucesiva.

`analizar_campana.py` genera tablas y gráficas a partir de las salidas originales. El roofline se puede regenerar por separado.

```bash
python3 Lab2_ej6_roofline.py --datos resultados/server-ia_20261210/roofline.json \
    --salida resultados/server-ia_20261210/roofline.png
```

La carpeta de resultados proporciona la evidencia de medición. La entrega académica requiere un único PDF con código seleccionable, tablas, figuras, razonamiento del equipo y declaración de herramientas.

## Revisión antes de medir

- El reparto MPI, el doble buffer, las fronteras y la reutilización de cada conductividad se contrastaron con el enunciado.
- El verificador ahora devuelve un error real ante un campo incorrecto, exige igualdad exacta donde corresponde y rechaza valores no finitos.
- El desglose CUDA toma subida, cálculo y bajada de la misma repetición mediana del total. Se comprueban las reservas de memoria de los tiempos y los errores de los lanzamientos y la liberación de recursos.
- Los acumuladores de los techos CPU y GPU usan una recurrencia acotada. Los coeficientes originales de crecimiento podían desbordar a infinito en ejecuciones largas.
- El roofline lee los techos y puntos de la campaña, con un convenio de bytes coherente. Se retiraron las constantes de rendimiento de otra máquina del generador.
- El Makefile evita la selección fija de G++ 13 de los comandos originales, incompatible con el Toolkit 12.0 del servidor.

La preparación, revisión y ejecución de esta campaña se hicieron con asistencia de Codex. Esa participación debe incorporarse a la declaración de herramientas de la memoria.
