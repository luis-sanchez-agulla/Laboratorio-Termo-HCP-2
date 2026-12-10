# -*- coding: utf-8 -*-
"""Lab2_ej6_roofline.py - dibuja el diagrama roofline del Ejercicio 6 con los
cuatro techos MEDIDOS y los puntos medidos (ver Lab2_ej6_analisis.md para el
detalle de cada cifra y de dónde sale).

Los techos de memoria salen de programas independientes del Jacobi
(Lab2_stream_cpu, Lab2_stream_gpu): si salieran de los tiempos del propio
Jacobi, los puntos del modo 0 caerían sobre la rampa por construcción. Antes
de dibujar, el script comprueba que ningún punto quede por encima de su techo:
si pasa, hay un error en la cuenta de bytes o en la medida del techo, y se
avisa en vez de dibujar un diagrama imposible.

Uso: python3 Lab2_ej6_roofline.py   (escribe Lab2_ej6_roofline.png)
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

AZUL = "#2F5D9A"   # CPU
VERDE = "#1E7A4D"  # GPU
TINTA = "#262626"

# --- techos medidos ----------------------------------------------------------
# RELLENAR con las medidas en la máquina de medida antes de dibujar.
BW_CPU = None        # GB/s: Lab2_stream_cpu <hilos>, el mayor gbs_12B_max al barrer hilos
BW_GPU = None        # GB/s: Lab2_stream_gpu, gbs_max
COMPUTE_CPU = None   # GFLOP/s: Lab2_techo_cpu (CADENAS = 64), el mayor al barrer de 1 a 16 hilos
COMPUTE_GPU = 8000.0  # GFLOP/s: Lab2_techo_gpu, sostenido (ver la nota del turbo en el análisis)

# --- convenio de la cuenta (apartado 1 del análisis) -------------------------
BYTES_FLOAT = 8    # bytes por casilla en float: 4 leídos de la malla vieja + 4 escritos
BYTES_DOUBLE = 16  # lo mismo en double
OPS_MODO0 = 5
OPS_MODO1 = 33     # 21 de aritmética + 4 exponenciales a 3 operaciones cada una

# --- puntos medidos: (nombre, plataforma, operaciones, bytes, GOP/s) ---------
# GOP/s = operaciones por casilla × casillas interiores × pasos / tiempo.
puntos = [
    ("CPU, modo 0", "CPU", OPS_MODO0, BYTES_FLOAT, 14.57),           # Lab2_omp 8192 20 0 16 5
    ("CPU, modo 1", "CPU", OPS_MODO1, BYTES_FLOAT, 14.15),           # Lab2_omp 8192 5 1 16 5
    ("CPU, modo 0, double", "CPU", OPS_MODO0, BYTES_DOUBLE, 5.88),   # Lab2_ej1_double 4096 200 0 5
    ("GPU, modo 0", "GPU", OPS_MODO0, BYTES_FLOAT, 164.0),           # Lab2_ej4 8192 20 0 32 8 5 (kernel)
    ("GPU, modo 1", "GPU", OPS_MODO1, BYTES_FLOAT, 1065.8),          # Lab2_ej4 8192 20 1 32 8 5 (kernel)
]


def es(v, dec=1):
    """Número con formato español: coma decimal y espacio para los miles."""
    texto = f"{v:,.{dec}f}".replace(",", " ").replace(".", ",")
    return texto


def main():
    faltan = [n for n, v in (("BW_CPU", BW_CPU), ("BW_GPU", BW_GPU),
                             ("COMPUTE_CPU", COMPUTE_CPU)) if v is None]
    if faltan:
        sys.exit("faltan techos por medir y rellenar arriba: " + ", ".join(faltan))

    techos = {"CPU": (BW_CPU, COMPUTE_CPU, AZUL), "GPU": (BW_GPU, COMPUTE_GPU, VERDE)}

    # Comprobación de coherencia: ningún punto puede superar su techo
    incoherente = False
    for nombre, plat, ops, byt, gops in puntos:
        bw, comp, _ = techos[plat]
        inten = ops / byt
        limite = min(inten * bw, comp)
        bw_deducido = gops / inten
        print(f"{nombre:22s} I = {es(inten, 3):>6s} op/byte  {es(gops):>8s} GOP/s  "
              f"ancho de banda deducido {es(bw_deducido):>7s} GB/s  "
              f"({es(100 * gops / limite):>5s} % de su techo)")
        if gops > limite * 1.02:
            print(f"   AVISO: {nombre} queda POR ENCIMA de su techo. Revisad la cuenta de "
                  f"bytes o la medida del techo: no se justifica, se corrige.")
            incoherente = True
    if incoherente:
        sys.exit("diagrama no dibujado: hay puntos por encima de su techo")

    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=200)
    x = np.logspace(np.log10(0.1), np.log10(1000), 400)

    for plat, (bw, comp, color) in techos.items():
        ax.plot(x, np.minimum(x * bw, comp), color=color, linewidth=2.2)
        ax.text(x[-1], comp * 1.12, f"techo de cálculo {plat}: {es(comp, 0)} GFLOP/s",
                color=color, fontsize=8.3, ha="right", va="bottom")
        # etiqueta de la rampa al principio del eje y por encima de la línea,
        # donde no hay puntos
        xr = 0.13
        ax.text(xr, xr * bw * 1.35, f"memoria {plat}: {es(bw)} GB/s",
                color=color, fontsize=8.3, ha="left", va="bottom",
                rotation=34, rotation_mode="anchor")

    marcas = {"CPU, modo 0": "o", "CPU, modo 1": "s", "CPU, modo 0, double": "^",
              "GPU, modo 0": "o", "GPU, modo 1": "s"}
    for nombre, plat, ops, byt, gops in puntos:
        color = techos[plat][2]
        inten = ops / byt
        ax.scatter([inten], [gops], color=color, marker=marcas[nombre], s=70, zorder=5,
                   edgecolor="white", linewidth=0.8)
        # etiqueta a la derecha y algo por debajo: ahí la rampa ya ha subido
        ax.annotate(nombre, (inten, gops), xytext=(8, -7), textcoords="offset points",
                    fontsize=8.3, color=TINTA, ha="left", va="top")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.1, 1000)
    ax.set_ylim(1, 30000)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: es(v, 0) if v >= 1 else es(v, 1)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: es(v, 0)))
    ax.set_xlabel("Intensidad aritmética (operaciones / byte, escala log.)", color=TINTA)
    ax.set_ylabel("Rendimiento (GOP/s, escala log.)", color=TINTA)
    ax.grid(True, which="major", linewidth=0.5, color="#E3E3E3")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.tight_layout()
    fig.savefig("Lab2_ej6_roofline.png", dpi=200, facecolor="white")
    print("figura guardada en Lab2_ej6_roofline.png")


if __name__ == "__main__":
    main()
