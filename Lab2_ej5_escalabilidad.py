#!/usr/bin/env python3
"""Lab2_ej5_escalabilidad.py - arnes de medida del Ejercicio 5.

Tres subcomandos, uno por experimento. Cada uno escribe un CSV, y las
tablas y gráficas de la memoria salen de ese CSV (así se pueden reproducir).

  fuerte   N fijo; speedup y eficiencia de OpenMP y MPI frente a la referencia
           secuencial (Lab2_ej1), en los dos modos.
  debil    trabajo por trabajador constante; tiempo frente a trabajadores.
           N crece como n1 · √p (ver n_debil, más abajo).
  techo    el bucle de aritmética sobre registros (Lab2_ej5_techo), de 1 a P
           hilos: el techo real de la máquina.

Todas las decisiones de la campaña son argumentos, sin valores por defecto
escondidos: N, pasos, repeticiones, criterio de agregación y listas de
trabajadores se declaran al llamar, y quedan en la ficha de reproducibilidad.

Ejemplos (los números son de ejemplo: los eliges tú y los justificas):
  python3 Lab2_ej5_escalabilidad.py fuerte --N 4096 --pasos 100 --reps 5 \\
      --agrega mediana --omp 1 2 4 8 12 24 --mpi 1 2 4 8 12 --salida fuerte.csv
  python3 Lab2_ej5_escalabilidad.py techo --trabajo 400000000 --reps 5 \\
      --agrega mediana --hilos 1 2 4 8 12 --salida techo.csv
"""
import argparse
import csv
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Mismo criterio que firma_ok() en heat.c y que Lab2_ej2_verifica.py
TOL_FIRMA = 1e-5

COLUMNAS = ["version", "precision", "N", "pasos", "modo", "trabajadores",
            "reps", "t_min", "t_mediana", "t_max", "suma", "norma2", "maxabs"]


def run(cmd, env_extra=None):
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    r = subprocess.run([str(x) for x in cmd], cwd=ROOT, text=True, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.stderr.strip():
        sys.stderr.write(r.stderr)  # los avisos (p. ej. hilos pedidos y reales) no se tragan
    if r.returncode != 0:
        raise SystemExit(f"fallo ejecutando: {' '.join(str(x) for x in cmd)}")
    return r.stdout.strip()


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


def error_relativo(x, r):
    den = max(abs(r), 1e-300)
    return abs(x - r) / den


def firma_compatible(a, b):
    return all(error_relativo(a[c], b[c]) <= TOL_FIRMA
               for c in ("suma", "norma2", "maxabs"))


def tiempo(d, agrega):
    return d["t_min"] if agrega == "min" else d["t_mediana"]


def entorno_omp(enlace):
    """Fijar dónde van los hilos cambia los tiempos por factores grandes: lo
    que se use se declara en la ficha de reproducibilidad."""
    if enlace == "ninguno":
        return {}
    return {"OMP_PLACES": "cores", "OMP_PROC_BIND": enlace}


def lanza_omp(args, N, pasos, modo, hilos, reps):
    return parsea(run([ROOT / "Lab2_omp", N, pasos, modo, hilos, reps],
                      entorno_omp(args.enlace_omp)))


def lanza_mpi(N, pasos, modo, procs, reps):
    return parsea(run(["mpirun", "--oversubscribe", "-np", procs,
                       ROOT / "Lab2_ej3", N, pasos, modo, reps]))


def lanza_sec(N, pasos, modo, reps):
    return parsea(run([ROOT / "Lab2_ej1", N, pasos, modo, reps]))


def hay_mpi():
    if shutil.which("mpirun") is None:
        print("aviso: no se encuentra mpirun; se omite MPI")
        return False
    return True


def escribe(ruta, filas):
    campos = list(filas[0].keys())
    with open(ruta, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)
    print(f"escrito {ruta} ({len(filas)} filas)")


# --------------------------------------------------------------- fuerte ----
def fuerte(args):
    filas = []
    for modo in args.modos:
        base = lanza_sec(args.N, args.pasos, modo, args.reps)
        t_base = tiempo(base, args.agrega)
        print(f"modo {modo}: referencia secuencial {t_base:.4f} s")
        medidas = [("omp", p, lanza_omp(args, args.N, args.pasos, modo, p, args.reps))
                   for p in args.omp]
        if args.mpi and hay_mpi():
            medidas += [("mpi", p, lanza_mpi(args.N, args.pasos, modo, p, args.reps))
                        for p in args.mpi]
        for nombre, p, d in medidas:
            t = tiempo(d, args.agrega)
            sp = t_base / t
            filas.append({"version": nombre, "modo": modo, "N": args.N,
                          "pasos": args.pasos, "trabajadores": d["trabajadores"],
                          "agrega": args.agrega, "t_base": f"{t_base:.6f}",
                          "t": f"{t:.6f}", "speedup": f"{sp:.3f}",
                          "eficiencia": f"{sp / d['trabajadores']:.3f}",
                          "firma_ok": int(firma_compatible(d, base))})
            print(f"  {nombre} P={d['trabajadores']:<3d} t={t:.4f}  speedup={sp:.2f}  "
                  f"firma={'OK' if filas[-1]['firma_ok'] else 'FALLO'}")
    if any(f["firma_ok"] == 0 for f in filas):
        print("ATENCION: hay versiones cuya firma no cuadra; esos tiempos no cuentan.")
    escribe(args.salida, filas)


# ---------------------------------------------------------------- debil ----
def n_debil(p, n1):
    """N que hay que usar con p trabajadores en la escalabilidad débil.

    La placa tiene N × N casillas. Para que cada trabajador tenga siempre las
    mismas que con uno solo (n1²), el total tiene que ser p · n1², así que
    N² = p · n1², es decir, N = n1 · √p.

    Se redondea al entero más próximo. El error que introduce el redondeo en
    las casillas por trabajador es menor que 2/N en relación (con n1 = 2048,
    por debajo del 0,1 %), y la columna casillas_por_trabajador del CSV deja
    constancia del valor exacto de cada fila.

    Contamos casillas totales, no solo las interiores: con N de miles, los
    bordes son menos del 0,2 % de la placa."""
    return int(round(n1 * math.sqrt(p)))


def debil(args):
    filas = []
    for modo in args.modos:
        for p in args.trabajadores:
            N = n_debil(p, args.n1)
            medidas = [("omp", lanza_omp(args, N, args.pasos, modo, p, args.reps))]
            if hay_mpi():
                medidas.append(("mpi", lanza_mpi(N, args.pasos, modo, p, args.reps)))
            for nombre, d in medidas:
                t = tiempo(d, args.agrega)
                fila = {"version": nombre, "modo": modo, "N": N, "pasos": args.pasos,
                        "trabajadores": d["trabajadores"], "agrega": args.agrega,
                        "casillas_por_trabajador": N * N // p, "t": f"{t:.6f}"}
                if args.verifica:
                    sec = lanza_sec(N, args.pasos, modo, 1)
                    fila["firma_ok"] = int(firma_compatible(d, sec))
                filas.append(fila)
                print(f"  modo {modo} {nombre} P={p:<3d} N={N:<6d} t={t:.4f}")
        # eficiencia débil = t(1 trabajador) / t(P): 1,0 significa «tarda lo mismo»
        for fila in filas:
            if fila["modo"] == modo and "eficiencia_debil" not in fila:
                base = next(f for f in filas if f["modo"] == modo
                            and f["version"] == fila["version"]
                            and f["trabajadores"] == args.trabajadores[0])
                fila["eficiencia_debil"] = f"{float(base['t']) / float(fila['t']):.3f}"
    escribe(args.salida, filas)


# ---------------------------------------------------------------- techo ----
def techo(args):
    exe = ROOT / "Lab2_ej5_techo"
    filas, t1 = [], None
    for p in args.hilos:
        linea = run([exe, args.trabajo, p, args.reps], entorno_omp(args.enlace_omp))
        c = linea.split(",")
        t = float(c[5]) if args.agrega == "min" else float(c[6])
        if t1 is None:
            t1 = t
        filas.append({"hilos": int(c[3]), "trabajo_total": int(c[2]),
                      "agrega": args.agrega, "t": f"{t:.6f}",
                      "speedup": f"{t1 / t:.3f}", "gflops": c[8]})
        print(f"  P={filas[-1]['hilos']:<3d} t={t:.4f}  speedup={filas[-1]['speedup']}  "
              f"{c[8]} GFLOP/s")
    escribe(args.salida, filas)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def comunes(p):
        p.add_argument("--reps", type=int, required=True)
        p.add_argument("--agrega", choices=("min", "mediana"), required=True,
                       help="criterio de agregación de las repeticiones (se declara)")
        p.add_argument("--enlace-omp", default="ninguno",
                       choices=("ninguno", "close", "spread"),
                       help="OMP_PROC_BIND (con OMP_PLACES=cores); se declara")
        p.add_argument("--salida", required=True)

    f = sub.add_parser("fuerte")
    f.add_argument("--N", type=int, required=True)
    f.add_argument("--pasos", type=int, required=True)
    f.add_argument("--modos", type=int, nargs="+", default=[0, 1])
    f.add_argument("--omp", type=int, nargs="+", required=True)
    f.add_argument("--mpi", type=int, nargs="*", default=[])
    comunes(f)
    f.set_defaults(fn=fuerte)

    d = sub.add_parser("debil")
    d.add_argument("--n1", type=int, required=True, help="N con 1 trabajador")
    d.add_argument("--pasos", type=int, required=True)
    d.add_argument("--modos", type=int, nargs="+", default=[0, 1])
    d.add_argument("--trabajadores", type=int, nargs="+", required=True)
    d.add_argument("--verifica", action="store_true",
                   help="comprueba la firma contra la secuencial en cada N (tarda)")
    comunes(d)
    d.set_defaults(fn=debil)

    t = sub.add_parser("techo")
    t.add_argument("--trabajo", type=int, required=True)
    t.add_argument("--hilos", type=int, nargs="+", required=True)
    comunes(t)
    t.set_defaults(fn=techo)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
