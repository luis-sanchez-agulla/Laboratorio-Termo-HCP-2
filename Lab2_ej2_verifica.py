#!/usr/bin/env python3
"""Lab2_ej2_verifica.py - arnes del Ejercicio 2: construye la tabla de firmas
de las tres versiones (secuencial, OpenMP, MPI, GPU) y hace las comprobaciones
que pide el ejercicio: el reparto que no divide, la misma ejecucion repetida,
y la comparacion float/double hecha a proposito con la tolerancia que ya NO
vale (la del Laboratorio 1).

Ademas de la firma, compara los CAMPOS casilla a casilla: cada version
guarda su campo final en binario (argumento fichero_campo) y se calcula la
mayor diferencia absoluta contra el de la secuencial. Es lo que permite decir
que OpenMP y MPI salen bit a bit identicos (diferencia exactamente 0) y
medir cuanto se separa la GPU en el modo 1, como pide el apartado V.C.

No mide tiempos con animo de informe de rendimiento (eso es el Ejercicio 5);
aqui los `reps` son minimos porque lo unico que importa es el resultado.

Uso: python3 Lab2_ej2_verifica.py [--omitir-compilacion]
"""
import argparse
import array
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Mismo criterio que firma_ok() en heat.c: error relativo <= tol en las tres
# componentes de la firma (suma, norma2, maxabs).
TOL_FIRMA = 1e-5
# Criterio del campo (apartado V.C): mayor diferencia casilla a casilla <= 1e-3
# grados, unas 30 veces la mayor diferencia esperable entre float y double.
TOL_CAMPO = 1e-3
TOL_LAB1 = 1e-9  # la tolerancia del Laboratorio 1 (en double): ya no vale aqui

CAMPOS = ROOT / "campos"  # aqui se guardan los campos finales en binario


def error_relativo(x, r):
    den = abs(r)
    if den < 1e-300:
        den = 1e-300
    return abs(x - r) / den


def firma_ok(a, b, tol):
    campos = ("suma", "norma2", "maxabs")
    errores = {c: error_relativo(a[c], b[c]) for c in campos}
    ok = all(errores[c] <= tol for c in campos)
    return ok, errores


def lee_campo(ruta, precision):
    """Lee un campo guardado por cualquiera de las versiones (float o double)."""
    datos = array.array("d" if precision == "double" else "f")
    with open(ruta, "rb") as f:
        datos.frombytes(f.read())
    return datos


def dif_max(a, b):
    """Mayor diferencia absoluta casilla a casilla (como campo_dif_max en heat.c)."""
    if len(a) != len(b):
        raise SystemExit("los dos campos no tienen el mismo tamano")
    try:
        import numpy as np
        x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            return math.inf
        return float(np.max(np.abs(x - y)))
    except ImportError:
        if any(not math.isfinite(x) for x in a) or any(not math.isfinite(x) for x in b):
            return math.inf
        return max(abs(x - y) for x, y in zip(a, b))


def ruta_campo(nombre):
    CAMPOS.mkdir(exist_ok=True)
    ruta = CAMPOS / f"{nombre}.bin"
    if ruta.exists():
        ruta.unlink()  # MPI escribe con MPI_File_write_at y no trunca el fichero
    return ruta


def run(cmd):
    r = subprocess.run([str(x) for x in cmd], cwd=ROOT, text=True,
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        raise SystemExit(f"fallo ejecutando: {' '.join(str(x) for x in cmd)}")
    return r.stdout.strip()


COLUMNAS = ["version", "precision", "N", "pasos", "modo", "trabajadores",
            "reps", "t_min", "t_mediana", "t_max", "suma", "norma2", "maxabs"]


def parsea(linea):
    campos = linea.strip().split(",")
    d = {}
    for i, nombre in enumerate(COLUMNAS):
        v = campos[i]
        if nombre in ("version", "precision"):
            d[nombre] = v
        elif nombre in ("suma", "norma2", "maxabs", "t_min", "t_mediana", "t_max"):
            d[nombre] = float(v)
        else:
            d[nombre] = int(v)
    return d


def compila(omitir):
    binarios = {
        "Lab2_ej1": ["gcc", "-O3", "-march=native", "-Wall", "-Wextra", "-std=c11",
                     "-o", "Lab2_ej1", "Lab2_ej1.c", "heat.c", "-lm"],
        "Lab2_ej1_double": ["gcc", "-O3", "-march=native", "-Wall", "-Wextra", "-std=c11",
                             "-DUSA_DOUBLE", "-o", "Lab2_ej1_double", "Lab2_ej1.c", "heat.c", "-lm"],
        "Lab2_omp": ["gcc", "-O3", "-march=native", "-fopenmp", "-Wall", "-Wextra", "-std=c11",
                     "-o", "Lab2_omp", "Lab2_omp.c", "heat.c", "-lm"],
        "Lab2_ej3": ["mpicc", "-O3", "-march=native", "-Wall", "-Wextra", "-std=c11",
                     "-o", "Lab2_ej3", "Lab2_ej3.c", "heat.c", "-lm"],
    }
    if shutil.which("nvcc"):
        binarios["Lab2_ej4"] = ["nvcc", "-O3", "-ccbin", "g++-13",
                                  "-o", "Lab2_ej4", "Lab2_ej4.cu", "heat.c", "-lm"]
        binarios["Lab2_ej4"][3] = os.environ.get("NVCC_CCBIN", "g++-12")
    else:
        print("aviso: no se encuentra nvcc; se omite la version CUDA de la tabla")

    if omitir:
        return binarios
    for nombre, cmd in binarios.items():
        print(f"compilando {nombre}...", flush=True)
        run(cmd)
    return binarios


def tabla_firmas(N, pasos, reps, binarios):
    filas = []
    for modo in (0, 1):
        campo = ruta_campo(f"sec_m{modo}")
        sec = parsea(run([ROOT / "Lab2_ej1", N, pasos, modo, reps, campo]))
        sec["campo"] = campo
        filas.append(sec)

        for hilos in (1, 4, 8):
            campo = ruta_campo(f"omp{hilos}_m{modo}")
            fila = parsea(run([ROOT / "Lab2_omp", N, pasos, modo, hilos, reps, campo]))
            fila["campo"] = campo
            filas.append(fila)

        for procs in (1, 4, 8):
            campo = ruta_campo(f"mpi{procs}_m{modo}")
            salida = run(["mpirun", "--oversubscribe", "-np", str(procs),
                          str(ROOT / "Lab2_ej3"), str(N), str(pasos), str(modo), str(reps),
                          str(campo)])
            fila = parsea(salida)  # Lab2_ej3 anade 2 columnas: se ignoran aqui
            fila["campo"] = campo
            filas.append(fila)

        if "Lab2_ej4" in binarios:
            campo = ruta_campo(f"cuda_m{modo}")
            salida = run([ROOT / "Lab2_ej4", N, pasos, modo, 32, 8, reps, campo])
            # Lab2_ej4 anade columnas extra: solo nos interesan las 13 comunes
            fila = parsea(",".join(salida.split(",")[:13]))
            fila["campo"] = campo
            filas.append(fila)

    print(f"\n=== Tabla de firmas: N={N}, pasos={pasos} ===")
    print(f"tolerancias: firma, error relativo <= {TOL_FIRMA:.0e}; "
          f"campo, diferencia maxima <= {TOL_CAMPO:.0e} grados")
    cabecera = (f"{'version':8s} {'modo':4s} {'trab.':5s} {'suma':>14s} {'norma2':>14s} "
                f"{'maxabs':>10s}  {'err.rel.':>9s}  {'dif.campo':>9s}  veredicto")
    print(cabecera)
    referencias = {}
    for fila in filas:
        if fila["version"] == "sec":
            referencias[fila["modo"]] = fila
    for fila in filas:
        ref = referencias[fila["modo"]]
        ok, errores = firma_ok(fila, ref, TOL_FIRMA)
        err_max = max(errores.values())
        d = dif_max(lee_campo(fila["campo"], fila["precision"]),
                    lee_campo(ref["campo"], ref["precision"]))
        fila["dif_campo"] = d
        exacto = fila["version"] != "cuda" or fila["modo"] == 0
        if not ok or not math.isfinite(d) or d > TOL_CAMPO or (exacto and d != 0.0):
            veredicto = "FALLO"
        elif d == 0.0:
            veredicto = "OK (campo exacto)"
        else:
            veredicto = "OK (dentro de tolerancia)"
        print(f"{fila['version']:8s} {fila['modo']:<4d} {fila['trabajadores']:<5d} "
              f"{fila['suma']:14.6e} {fila['norma2']:14.6e} {fila['maxabs']:10.4f}  "
              f"{err_max:9.2e}  {d:9.2e}  {veredicto}")
        if veredicto == "FALLO":
            raise SystemExit("La verificacion ha fallado; los tiempos no son aceptables.")
    return filas


def reparto_no_divide(binarios):
    print("\n=== El reparto que no divide ===")
    for N, P in ((1000, 7), (1001, 6)):
        c_sec = ruta_campo(f"sec_N{N}")
        c_mpi = ruta_campo(f"mpi_N{N}_P{P}")
        sec = parsea(run([ROOT / "Lab2_ej1", N, 50, 0, 1, c_sec]))
        salida = run(["mpirun", "--oversubscribe", "-np", str(P),
                      str(ROOT / "Lab2_ej3"), str(N), "50", "0", "1", str(c_mpi)])
        mpi = parsea(salida)
        ok, errores = firma_ok(mpi, sec, TOL_FIRMA)
        d = dif_max(lee_campo(c_mpi, "float"), lee_campo(c_sec, "float"))
        print(f"N={N:5d} P={P}  resto={N % P}  err.rel.max={max(errores.values()):.2e}  "
              f"dif.campo={d:.2e}  {'OK' if ok and d <= TOL_CAMPO else 'FALLO'}")
        if not ok or d != 0.0:
            raise SystemExit("Fallo en el reparto MPI no divisible.")


def misma_ejecucion_cinco_veces(binarios):
    print("\n=== La misma ejecucion cinco veces (MPI, N=2048, P=4, modo 0) ===")
    firmas = []
    for k in range(5):
        salida = run(["mpirun", "--oversubscribe", "-np", "4",
                      str(ROOT / "Lab2_ej3"), "2048", "100", "0", "1"])
        firmas.append(parsea(salida))
        print(f"  ejecucion {k + 1}: suma={firmas[-1]['suma']:.12e} "
              f"norma2={firmas[-1]['norma2']:.12e} maxabs={firmas[-1]['maxabs']:.6f}")
    iguales = all(f["suma"] == firmas[0]["suma"] and f["norma2"] == firmas[0]["norma2"]
                  and f["maxabs"] == firmas[0]["maxabs"] for f in firmas)
    print("firma identica en las cinco ejecuciones:" , "SI" if iguales else "NO")
    if not iguales:
        raise SystemExit("La firma MPI cambia entre ejecuciones identicas.")


def comparacion_mal_hecha(binarios):
    print("\n=== La comparacion mal hecha a proposito (float vs double) ===")
    N, pasos = 1024, 300
    c_flt = ruta_campo("float_1024")
    c_dbl = ruta_campo("double_1024")
    flt = parsea(run([ROOT / "Lab2_ej1", N, pasos, 0, 1, c_flt]))
    dbl = parsea(run([ROOT / "Lab2_ej1_double", N, pasos, 0, 1, c_dbl]))
    d = dif_max(lee_campo(c_flt, "float"), lee_campo(c_dbl, "double"))
    ok_lab1, err_lab1 = firma_ok(flt, dbl, TOL_LAB1)
    ok_float, err_float = firma_ok(flt, dbl, TOL_FIRMA)
    print(f"N={N}, pasos={pasos}, modo 0: campo en float frente a la referencia en double")
    print(f"  mayor diferencia casilla a casilla: {d:.2e} grados")
    print(f"  campo con la tolerancia del Laboratorio 1 ({TOL_LAB1:.0e}): "
          f"{'OK' if d <= TOL_LAB1 else 'FALLO (esperado)'}")
    print(f"  campo con la tolerancia de este laboratorio ({TOL_CAMPO:.0e}): "
          f"{'OK (esperado)' if d <= TOL_CAMPO else 'FALLO'}")
    print(f"  firma con {TOL_LAB1:.0e}: err.rel.max={max(err_lab1.values()):.2e} -> "
          f"{'OK' if ok_lab1 else 'FALLO (esperado)'}")
    print(f"  firma con {TOL_FIRMA:.0e}:  err.rel.max={max(err_float.values()):.2e} -> "
          f"{'OK (esperado)' if ok_float else 'FALLO'}")
    if not math.isfinite(d) or d <= TOL_LAB1 or d > TOL_CAMPO or not ok_float:
        raise SystemExit("La prueba float/double no ha dado el resultado esperado.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--omitir-compilacion", action="store_true")
    ap.add_argument("--N", type=int, default=1024)
    ap.add_argument("--pasos", type=int, default=512)
    ap.add_argument("--reps", type=int, default=1)
    args = ap.parse_args()

    binarios = compila(args.omitir_compilacion)
    tabla_firmas(args.N, args.pasos, args.reps, binarios)
    reparto_no_divide(binarios)
    misma_ejecucion_cinco_veces(binarios)
    comparacion_mal_hecha(binarios)


if __name__ == "__main__":
    main()
