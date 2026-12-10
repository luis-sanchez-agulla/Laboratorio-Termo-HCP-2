#!/usr/bin/env python3
"""Lab2_ej7_comparacion.py - arnés del Ejercicio 7: la gráfica que lo junta todo.

Mide, para cada modo y cada tamaño de malla, las cuatro versiones con el MISMO
número de pasos y en la MISMA máquina:

  sec   la referencia secuencial (Lab2_ej1)
  omp   OpenMP con el número de hilos que se indique (el mejor del Ejercicio 5)
  mpi   MPI con el número de procesos que se indique (el mejor del Ejercicio 5)
  gpu   CUDA con transferencias (Lab2_ej4, tiempo total = subida + kernel + bajada)

y además el tiempo de solo el kernel de la GPU, que se dibuja aparte y
discontinuo: el usuario paga las tres fases, así que la comparación honesta
es con el total (apartado 8.2.4, «no solo el kernel»).

Cada versión se verifica contra la secuencial con su firma. Una versión que no
pasa la verificación no entra en la gráfica ni en la recomendación, por rápida
que sea.

Escribe un CSV con todas las medidas, la figura Lab2_ej7_comparacion.png y,
por pantalla, la versión más rápida (ya verificada) para cada tamaño y modo,
que es la base de la tabla de recomendación.

Ejemplo (los números se eligen y se justifican en la memoria):
  python3 Lab2_ej7_comparacion.py --N 512 1024 2048 4096 8192 \\
      --pasos0 100 --pasos1 10 --hilos 8 --procs 8 --reps 5 --agrega mediana \\
      --salida comparacion.csv

Con --solo-figura se vuelve a dibujar desde el CSV sin medir otra vez.
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOL_FIRMA = 1e-5  # el mismo criterio que firma_ok() y Lab2_ej2_verifica.py

COLUMNAS = ["version", "precision", "N", "pasos", "modo", "trabajadores",
            "reps", "t_min", "t_mediana", "t_max", "suma", "norma2", "maxabs"]

AZUL, NARANJA, VERDE, GRIS, TINTA = "#2F5D9A", "#C8641E", "#1E7A4D", "#8C8C8C", "#262626"
ESTILO = {
    "sec": ("Secuencial", GRIS, "o", "-"),
    "omp": ("OpenMP", AZUL, "s", "-"),
    "mpi": ("MPI", NARANJA, "^", "-"),
    "gpu": ("GPU con transferencias", VERDE, "D", "-"),
    "gpu_kernel": ("GPU, solo el kernel", VERDE, "D", "--"),
}


def run(cmd):
    r = subprocess.run([str(x) for x in cmd], cwd=ROOT, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.stderr.strip():
        sys.stderr.write(r.stderr)
    if r.returncode != 0:
        raise SystemExit(f"fallo ejecutando: {' '.join(str(x) for x in cmd)}")
    return r.stdout.strip()


def parsea(linea):
    c = linea.strip().split(",")
    d = {}
    for i, nombre in enumerate(COLUMNAS):
        if nombre in ("version", "precision"):
            d[nombre] = c[i]
        elif nombre in ("suma", "norma2", "maxabs", "t_min", "t_mediana", "t_max"):
            d[nombre] = float(c[i])
        else:
            d[nombre] = int(c[i])
    d["extra"] = c[len(COLUMNAS):]
    return d


def error_relativo(x, r):
    return abs(x - r) / max(abs(r), 1e-300)


def firma_ok(a, b):
    return all(error_relativo(a[k], b[k]) <= TOL_FIRMA for k in ("suma", "norma2", "maxabs"))


def es(v, dec=2):
    return f"{v:,.{dec}f}".replace(",", " ").replace(".", ",")


def tiempo_es(v):
    """Marca del eje de tiempos: los decimales justos para que no salga 0,000."""
    import math
    if v <= 0:
        return "0"
    dec = max(0, -int(math.floor(math.log10(v))))
    return es(v, dec)


def mide(args):
    hay_gpu = (ROOT / "Lab2_ej4").exists()
    hay_mpi = shutil.which("mpirun") is not None and (ROOT / "Lab2_ej3").exists()
    if not hay_gpu:
        print("aviso: no está Lab2_ej4 compilado; se mide sin la GPU "
              "(estas medidas NO valen para la memoria)")
    filas = []
    for modo in args.modos:
        pasos = args.pasos0 if modo == 0 else args.pasos1
        for N in args.N:
            sec = parsea(run([ROOT / "Lab2_ej1", N, pasos, modo, args.reps]))
            medidas = [("sec", sec, None)]
            medidas.append(("omp", parsea(run([ROOT / "Lab2_omp", N, pasos, modo,
                                                args.hilos, args.reps])), None))
            if hay_mpi:
                medidas.append(("mpi", parsea(run(["mpirun", "--oversubscribe", "-np",
                                                   args.procs, ROOT / "Lab2_ej3", N, pasos,
                                                   modo, args.reps])), None))
            if hay_gpu:
                g = parsea(run([ROOT / "Lab2_ej4", N, pasos, modo, args.bx, args.by,
                                args.reps]))
                # columnas extra de Lab2_ej4: bx, by, subida_ms, kernel_ms, bajada_ms, %transf
                medidas.append(("gpu", g, float(g["extra"][3]) / 1000.0))
            for nombre, d, t_kernel in medidas:
                t = d["t_min"] if args.agrega == "min" else d["t_mediana"]
                fila = {"version": nombre, "modo": modo, "N": N, "pasos": pasos,
                        "trabajadores": d["trabajadores"], "agrega": args.agrega,
                        "t": f"{t:.6f}", "firma_ok": int(firma_ok(d, sec))}
                if t_kernel is not None:
                    fila["t_kernel"] = f"{t_kernel:.6f}"
                filas.append(fila)
                print(f"modo {modo} N={N:<6d} {nombre:4s} t={t:.4f} s"
                      + (f"  (kernel {t_kernel:.4f} s)" if t_kernel is not None else "")
                      + ("" if fila["firma_ok"] else "  FIRMA MAL: no cuenta"))
    campos = ["version", "modo", "N", "pasos", "trabajadores", "agrega", "t", "t_kernel",
              "firma_ok"]
    with open(args.salida, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)
    print(f"escrito {args.salida}")


def lee(ruta):
    with open(ruta, newline="") as f:
        return list(csv.DictReader(f))


def recomendacion(filas):
    print("\n=== La más rápida para cada tamaño y modo (solo versiones verificadas) ===")
    for modo in sorted({int(f["modo"]) for f in filas}):
        print(f"modo {modo}:")
        for N in sorted({int(f["N"]) for f in filas if int(f["modo"]) == modo}):
            grupo = [f for f in filas if int(f["modo"]) == modo and int(f["N"]) == N
                     and f["firma_ok"] == "1"]
            orden = sorted(grupo, key=lambda f: float(f["t"]))
            t_sec = next(float(f["t"]) for f in grupo if f["version"] == "sec")
            texto = ", ".join(f"{f['version']} {es(t_sec / float(f['t']))}×" for f in orden)
            print(f"  N={N:<6d} gana {orden[0]['version']:4s}  (speedup frente a la "
                  f"secuencial: {texto})")
        # punto de cruce: primer N en que la GPU con transferencias gana a la mejor CPU
        cruce = None
        for N in sorted({int(f["N"]) for f in filas if int(f["modo"]) == modo}):
            g = [f for f in filas if int(f["modo"]) == modo and int(f["N"]) == N
                 and f["version"] == "gpu" and f["firma_ok"] == "1"]
            cpu = [float(f["t"]) for f in filas if int(f["modo"]) == modo and int(f["N"]) == N
                   and f["version"] in ("sec", "omp", "mpi") and f["firma_ok"] == "1"]
            if g and cpu and float(g[0]["t"]) < min(cpu):
                cruce = N
                break
        if cruce:
            print(f"  la GPU con transferencias gana a la mejor CPU a partir de N = {cruce}")
        elif any(f["version"] == "gpu" for f in filas):
            print("  la GPU con transferencias no gana a la mejor CPU en ningún tamaño medido")


def figura(filas, salida_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullLocator

    modos = sorted({int(f["modo"]) for f in filas})
    fig, axes = plt.subplots(1, len(modos), figsize=(7.2 if len(modos) == 1 else 11, 4.3),
                             dpi=200, squeeze=False)
    for ax, modo in zip(axes[0], modos):
        Ns = sorted({int(f["N"]) for f in filas if int(f["modo"]) == modo})
        for version in ("sec", "omp", "mpi", "gpu", "gpu_kernel"):
            col = "t_kernel" if version == "gpu_kernel" else "t"
            v = "gpu" if version == "gpu_kernel" else version
            pts = [(int(f["N"]), float(f[col])) for f in filas
                   if int(f["modo"]) == modo and f["version"] == v and f["firma_ok"] == "1"
                   and f.get(col)]
            if not pts:
                continue
            pts.sort()
            nombre, color, marca, linea = ESTILO[version]
            trab = next((f["trabajadores"] for f in filas if f["version"] == v), "")
            if version in ("omp", "mpi"):
                nombre += f" ({trab} {'hilos' if v == 'omp' else 'procesos'})"
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, marker=marca,
                    linestyle=linea, linewidth=2 if linea == "-" else 1.3, ms=5,
                    mec="white", mew=0.8, label=nombre,
                    alpha=1.0 if linea == "-" else 0.8)
        pasos = next(f["pasos"] for f in filas if int(f["modo"]) == modo)
        ax.set_title(f"Modo {modo} ({pasos} pasos)", fontsize=10, color=TINTA, loc="left")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(Ns)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: es(v, 0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: tiempo_es(v)))
        ax.set_xlabel("Tamaño de la malla N (escala log.)", color=TINTA)
        ax.set_ylabel("Tiempo (s, escala log.)", color=TINTA)
        ax.grid(True, which="major", color="#E3E3E3", linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    # una sola leyenda debajo de los paneles, para no tapar ninguna curva
    manejadores, etiquetas = [], []
    for ax in axes[0]:
        for h, e in zip(*ax.get_legend_handles_labels()):
            if e not in etiquetas:
                manejadores.append(h)
                etiquetas.append(e)
    fig.legend(manejadores, etiquetas, loc="lower center", ncol=len(etiquetas),
               fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(salida_png, facecolor="white")
    print(f"figura guardada en {salida_png}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--N", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192])
    ap.add_argument("--modos", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--pasos0", type=int, default=100, help="pasos en el modo 0")
    ap.add_argument("--pasos1", type=int, default=10, help="pasos en el modo 1")
    ap.add_argument("--hilos", type=int, default=8, help="hilos de OpenMP (el mejor del Ej. 5)")
    ap.add_argument("--procs", type=int, default=8, help="procesos de MPI (el mejor del Ej. 5)")
    ap.add_argument("--bx", type=int, default=32)
    ap.add_argument("--by", type=int, default=8)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--agrega", choices=("min", "mediana"), default="mediana")
    ap.add_argument("--salida", default="comparacion.csv")
    ap.add_argument("--figura", default="Lab2_ej7_comparacion.png")
    ap.add_argument("--solo-figura", action="store_true",
                    help="no mide: dibuja y resume desde el CSV ya existente")
    args = ap.parse_args()

    if not args.solo_figura:
        mide(args)
    filas = lee(args.salida)
    recomendacion(filas)
    figura(filas, args.figura)


if __name__ == "__main__":
    main()
