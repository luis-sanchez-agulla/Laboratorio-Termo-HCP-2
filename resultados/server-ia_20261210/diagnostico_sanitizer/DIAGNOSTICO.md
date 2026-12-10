# Compute Sanitizer: causa, corrección y comprobaciones

Diagnóstico realizado en server-ia el 10 de diciembre de 2026. Se conserva Compute Sanitizer 2022.4.1, CUDA Toolkit 12.0.140 y el controlador NVIDIA 595.112.07.

## Causa comprobada

El paquete de Ubuntu instala los componentes en dos carpetas:

- Bibliotecas: `/usr/lib/nvidia-cuda-toolkit/compute-sanitizer/`.
- Ejecutables auxiliares `TreeLauncherSubreaper` y `TreeLauncherTargetLdPreloadHelper`: `/usr/bin/`, ambos con permisos 755.

Primero faltaba la ruta de las bibliotecas. Al indicar `--injection-path` para resolverlo, Compute Sanitizer también buscaba los auxiliares en esa carpeta. El registro `strace_original.txt` demuestra que intentó ejecutar:

```text
execve("/usr/lib/nvidia-cuda-toolkit/compute-sanitizer/TreeLauncherSubreaper", ...)
= -1 ENOENT (No such file or directory)
```

La aplicación terminaba antes de ejecutar la primera llamada CUDA instrumentada. El mensaje sobre procesos hijos era una sugerencia genérica y `--target-processes all` no resolvía la ausencia del auxiliar en esa ubicación. Añadir únicamente `LD_LIBRARY_PATH` tampoco reunía los componentes necesarios.

## Corrección aplicada

`validar_gpu.py` localiza las bibliotecas y los dos auxiliares. Cuando están separados, crea enlaces a todos ellos en una carpeta temporal del usuario y utiliza esa carpeta como `--injection-path`. Los enlaces se eliminan al terminar. No requiere permisos de administrador ni cambios en la instalación del sistema.

La primera ejecución corregida está guardada en `prueba_layout.json`. Terminó con código 0 y `ERROR SUMMARY: 0 errors` sobre el mismo binario que antes no podía arrancar bajo la herramienta.

## Comprobaciones posteriores

La ejecución completa del script corregido pasó 16 comprobaciones:

- `memcheck` con `--leak-check full` e `initcheck`.
- Modo 0 y modo 1.
- Binarios `Lab2_ej4` y `Lab2_ej4_rapido` (`expf` y `__expf`).
- Mallas de 65×65 y 1025×1025, 9 pasos, bloques de 32×8. Ambos tamaños comprueban bloques incompletos.

Todas devolvieron código 0 y `ERROR SUMMARY: 0 errors`. El resumen está en `../sanitizer.json`, con las versiones, rutas de los componentes y hashes de fuentes y binarios. Los comandos, fechas y salidas completas se añaden a `../registros.jsonl`; cada prueba también tiene su propio archivo de texto. Los cuatro registros fallidos originales se conservan.

Además, se compiló un programa CUDA independiente con errores deliberados. `controles.json` conserva su fuente, la orden de compilación y las salidas:

| Control | Resultado esperado | Resultado observado |
| --- | --- | --- |
| Memoria válida | Código 0, sin errores | Código 0, 0 errores |
| Escritura fuera de una reserva | Código 99 y acceso inválido | Código 99, escritura inválida detectada |
| Lectura de memoria sin inicializar | Código 99 y lectura sin inicializar | Código 99, lectura sin inicializar detectada |

Esto comprueba que la instrumentación detecta errores en este entorno. Los tiempos obtenidos bajo instrumentación no se incorporan a las medidas de rendimiento. Las comprobaciones numéricas de campos completos siguen documentadas por separado.

## Repetición

Desde la raíz del repositorio en Linux, con los binarios compilados:

```bash
python3 validar_gpu.py --salida resultados/server-ia_20261210 --solo-sanitizer
python3 analizar_campana.py resultados/server-ia_20261210
```

El script devuelve un error si alguna comprobación falla o no aparece el resumen de cero errores. `--sanitizer` y `--injection-path` permiten indicar otra instalación.

## Referencias consultadas

- [Documentación oficial de Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/): herramientas, bibliotecas de inyección y códigos de salida.
- [Caso de empaquetado con el mismo mensaje en el foro de NVIDIA](https://forums.developer.nvidia.com/t/compute-sanitizer-always-report-target-application-terminated-before-first-instrumented-api-call/307383): motivó comprobar los auxiliares con `strace`. En aquel caso faltaban permisos; en server-ia, el fallo comprobado era la ubicación en la que se buscaban.
