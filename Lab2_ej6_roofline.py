# -*- coding: utf-8 -*-
"""Lab2_ej6_roofline.py - dibuja el diagrama roofline del Ejercicio 6 con los
cuatro techos MEDIDOS y los puntos registrados en roofline.json. Cada campaña
conserva sus propios techos y su convenio de operaciones y bytes.

Los techos de memoria salen de programas independientes del Jacobi
(Lab2_stream_cpu, Lab2_stream_gpu): si salieran de los tiempos del propio
Jacobi, los puntos del modo 0 caerían sobre la rampa por construcción. Antes
de dibujar, el script comprueba que ningún punto quede por encima de su techo:
si pasa, hay un error en la cuenta de bytes o en la medida del techo, y se
avisa en vez de dibujar un diagrama imposible.

Uso: python3 Lab2_ej6_roofline.py --datos resultados/campana/roofline.json
     --salida resultados/campana/roofline.png
"""
import sys
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

AZUL = "#2F5D9A"   # CPU
VERDE = "#1E7A4D"  # GPU
TINTA = "#262626"

def es(v, dec=1):
    """Número con formato español: coma decimal y espacio para los miles."""
    texto = f"{v:,.{dec}f}".replace(",", " ").replace(".", ",")
    return texto


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, required=True, help="roofline.json de analizar_campana.py")
    parser.add_argument("--salida", type=Path, default=Path("Lab2_ej6_roofline.png"))
    args = parser.parse_args()
    datos = json.loads(args.datos.read_text())
    techos = {nombre: (datos["techos"][nombre]["bw"], datos["techos"][nombre]["compute"], color)
              for nombre, color in (("CPU", AZUL), ("GPU", VERDE))}
    puntos = [(p["nombre"], p["plataforma"], p["ops"], p["bytes"], p["gops"])
              for p in datos["puntos"]]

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
        ax.scatter([inten], [gops], color=color, marker=marcas.get(nombre, "D"), s=70, zorder=5,
                   edgecolor="white", linewidth=0.8)
        # etiqueta a la derecha y algo por debajo: ahí la rampa ya ha subido
        offsets = {"CPU, modo 0": (55, -50),
                   "CPU, modo 0, secuencial float": (55, 0),
                   "CPU, modo 0, double": (10, 15)}
        etiquetas = {"CPU, modo 0": "CPU OpenMP, modo 0",
                     "CPU, modo 1": "CPU OpenMP, modo 1",
                     "CPU, modo 0, secuencial float": "CPU serie, float",
                     "CPU, modo 0, double": "CPU serie, double"}
        offset = offsets.get(nombre, (8, -7))
        ax.annotate(etiquetas.get(nombre, nombre), (inten, gops), xytext=offset, textcoords="offset points",
                    fontsize=8.3, color=TINTA, ha="left", va="top",
                    arrowprops={"arrowstyle": "-", "color": color, "lw": .7})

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
    fig.savefig(args.salida, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"figura guardada en {args.salida}")


if __name__ == "__main__":
    main()
