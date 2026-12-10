# -*- coding: utf-8 -*-
"""Lab2_ej6_roofline.py - dibuja el diagrama roofline del Ejercicio 6 a partir
de los techos y los puntos medidos (ver Lab2_ej6_analisis.md para el detalle
de cada cifra y de donde sale)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AZUL = "#2F5D9A"     # CPU
VERDE = "#1E7A4D"    # GPU
GRIS = "#7F7F7F"

# --- techos medidos (Lab2_techo_cpu.c, Lab2_techo_gpu.cu, Lab2_omp/Lab2_ej4 modo 0) ---
BW_CPU = 23.31      # GB/s, Lab2_omp N=8192 pasos=20 modo0 16 hilos
BW_GPU = 262.36     # GB/s, Lab2_ej4 N=8192 pasos=20 modo0 32x8 (solo kernel)
COMPUTE_CPU = 166.7  # GFLOP/s, Lab2_techo_cpu, pico en 14 hilos
COMPUTE_GPU = 8000.0  # GFLOP/s, Lab2_techo_gpu, sostenido (ver nota sobre el turbo)

puntos = [
    # (nombre, intensidad op/byte, GOP/s, color, marcador)
    ("CPU, modo 0",        0.625,   14.57, AZUL,  "o"),
    ("CPU, modo 1",        4.125,   14.15, AZUL,  "s"),
    ("CPU, modo 0, double", 0.3125,  5.88, AZUL,  "^"),
    ("GPU, modo 0",        0.625,  164.0,  VERDE, "o"),
    ("GPU, modo 1",        4.125, 1065.8,  VERDE, "s"),
]

fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=200)

x = np.logspace(np.log10(0.1), np.log10(100), 200)

for bw, techo, color, nombre in [
    (BW_CPU, COMPUTE_CPU, AZUL, "CPU"),
    (BW_GPU, COMPUTE_GPU, VERDE, "GPU"),
]:
    y = np.minimum(x * bw, techo)
    ax.plot(x, y, color=color, linewidth=2.2)
    codo = techo / bw
    ax.text(x[-1], techo * 1.08, f"techo cálculo {nombre}\n{techo:,.0f} GFLOP/s",
            color=color, fontsize=8.5, ha="right", va="bottom")
    ax.text(codo * 0.55, bw * codo * 0.55 * 0.45, f"techo memoria {nombre}\n{bw:.1f} GB/s",
            color=color, fontsize=8.5, ha="center", rotation=38, rotation_mode="anchor")

for nombre, inten, gops, color, marker in puntos:
    ax.scatter([inten], [gops], color=color, marker=marker, s=70, zorder=5,
               edgecolor="white", linewidth=0.6)
    dy = 1.5 if gops < 100 else 1.25
    ax.annotate(nombre, (inten, gops), xytext=(inten * 1.12, gops * dy),
                fontsize=8.3, color="#262626")

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.1, 100)
ax.set_ylim(1, 20000)
ax.set_xlabel("Intensidad aritmética (operaciones / byte)")
ax.set_ylabel("Rendimiento (GOP/s, escala log.)")
ax.grid(True, which="both", linewidth=0.4, color="#E3E3E3")
ax.set_axisbelow(True)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)

fig.tight_layout()
fig.savefig("Lab2_ej6_roofline.png", dpi=200)
print("figura guardada en Lab2_ej6_roofline.png")
