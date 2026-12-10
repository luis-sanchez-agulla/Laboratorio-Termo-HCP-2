#!/usr/bin/env python3
"""Recalcula tablas y figuras a partir de una campaña real, sin lanzar mediciones."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


def escribe_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tabla(rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    lines = ["| " + " | ".join(keys) + " |", "| " + " | ".join(["---"] * len(keys)) + " |"]
    for row in rows:
        values = [f"{row[k]:.6g}" if isinstance(row.get(k), float) else str(row.get(k, "")) for k in keys]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def resumen_sanitizer(out):
    path = out / "sanitizer.json"
    if not path.is_file():
        return ("Los intentos originales de Compute Sanitizer no pudieron instrumentar el binario. "
                "Los errores se conservan en registros.jsonl y los archivos memcheck/initcheck. "
                "No consta una validación de memoria completada. La verificación numérica sí pasó.")
    summary = json.loads(path.read_text(encoding="utf-8"))
    tests = summary["pruebas"]
    if not summary["correcto"] or not tests or not all(p["correcto"] and p["returncode"] == 0 for p in tests):
        raise RuntimeError("La última validación de Compute Sanitizer no ha pasado.")
    return (f"Compute Sanitizer completó {len(tests)} comprobaciones sin errores: memcheck con "
            "detección de fugas e initcheck, modos 0 y 1, binarios expf y __expf, N=65 y N=1025, "
            "9 pasos y bloques de 32×8. Son tamaños con bloques incompletos. "
            "Los registros están en sanitizer.json, registros.jsonl y los nuevos archivos memcheck/initcheck. "
            "El fallo inicial se resolvió reuniendo las bibliotecas y los ejecutables auxiliares separados "
            "por el paquete de Ubuntu; no fue necesario actualizar CUDA ni el controlador. "
            "Se conservan los intentos fallidos y el diagnóstico en diagnostico_sanitizer/DIAGNOSTICO.md. "
            "Un control separado confirmó que la herramienta detecta una escritura fuera de límites "
            "y una lectura sin inicializar. Los tiempos instrumentados no se usan para medir rendimiento. "
            "La comprobación numérica de campos completos se conserva por separado.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resultados", type=Path)
    args = parser.parse_args()
    out = args.resultados.resolve()
    rows = list(csv.DictReader((out / "medidas.csv").open()))
    for row in rows:
        for key in ["N", "pasos", "modo", "trabajadores", "reps", "bx", "by"]:
            if row.get(key):
                row[key] = int(row[key])
        for key in ["t_min", "t_mediana", "t_max", "subida_ms", "kernel_ms", "bajada_ms",
                    "pct_transferencia", "frac_comunicacion", "t_comunicacion_max"]:
            if row.get(key):
                row[key] = float(row[key])
    records = [json.loads(line) for line in (out / "registros.jsonl").read_text().splitlines()]
    for r in records:
        if r["returncode"] and not r["grupo"].startswith(("memcheck", "initcheck")):
            raise RuntimeError("Hay ejecuciones fallidas sin resolver en el registro.")
    if any(r.get("firma_ok") == "0" for r in rows):
        raise RuntimeError("Hay firmas incorrectas.")
    references = {(r["N"], r["pasos"], r["modo"]): r for r in rows if r["grupo"] == "referencias"}
    best = json.loads((out / "trabajadores_elegidos.json").read_text())

    def selected(group):
        return [r for r in rows if r["grupo"] == group]

    def figure(name, draw):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
        for mode, ax in enumerate(axes):
            ax.set_title(f"Modo {mode}")
            draw(ax, mode)
            ax.grid(alpha=.22)
        fig.savefig(out / name, dpi=180)
        plt.close(fig)

    precision = []
    for N in [2048, 4096, 8192]:
        values = {r["variante"]: r["t_mediana"] for r in selected("precision") if r["N"] == N}
        precision.append({"N": N, "pasos": 300, "float_s": values["sec"], "double_s": values["double"],
                          "double_div_float": values["double"] / values["sec"]})
    escribe_csv(out / "precision.csv", precision)
    base_rows = [{"N": r["N"], "pasos": r["pasos"], "modo": r["modo"],
                  "t_min_s": r["t_min"], "mediana_s": r["t_mediana"], "t_max_s": r["t_max"]}
                 for r in selected("referencias")]
    escribe_csv(out / "referencias.csv", base_rows)

    strong = []
    for r in selected("fuerte"):
        t_base = references[(r["N"], r["pasos"], r["modo"])]["t_mediana"]
        sp = t_base / r["t_mediana"]
        strong.append({"version": r["variante"], "modo": r["modo"], "N": r["N"], "pasos": r["pasos"],
                       "trabajadores": r["trabajadores"], "t_base_s": t_base,
                       "t_s": r["t_mediana"], "speedup": sp, "eficiencia": sp / r["trabajadores"]})
    escribe_csv(out / "fuerte.csv", strong)
    ceiling = []
    for record in records:
        if record["grupo"] == "techo_escalado":
            values = record["stdout"].strip().split(",")
            ceiling.append({"trabajadores": int(values[3]), "t_s": float(values[6]),
                            "gflops": float(values[8])})
    t1 = next(r["t_s"] for r in ceiling if r["trabajadores"] == 1)
    for r in ceiling:
        r["speedup"] = t1 / r["t_s"]
    escribe_csv(out / "techo_escalado.csv", ceiling)

    def strong_plot(ax, mode):
        for version in ["omp", "mpi"]:
            points = [r for r in strong if r["modo"] == mode and r["version"] == version]
            ax.plot([r["trabajadores"] for r in points], [r["speedup"] for r in points], "o-", label=version)
        ax.plot([r["trabajadores"] for r in ceiling], [r["speedup"] for r in ceiling], "s--", label="Techo medido")
        ax.plot([1, 24], [1, 24], ":", color="gray", label="Ideal")
        ax.set(xlabel="Trabajadores", ylabel="Speedup frente a la secuencial")
        ax.legend()
    figure("fuerte.png", strong_plot)
    def efficiency_plot(ax, mode):
        for version in ["omp", "mpi"]:
            points = [r for r in strong if r["modo"] == mode and r["version"] == version]
            ax.plot([r["trabajadores"] for r in points], [100*r["eficiencia"] for r in points],
                    "o-", label=version)
        ax.axhline(100, linestyle=":", color="gray")
        ax.set(xlabel="Trabajadores", ylabel="Eficiencia fuerte (%)")
        ax.legend()
    figure("eficiencia.png", efficiency_plot)

    weak = []
    for r in selected("debil"):
        tbase = next(p["t_mediana"] for p in selected("debil")
                     if p["variante"] == r["variante"] and p["modo"] == r["modo"] and p["trabajadores"] == 1)
        weak.append({"version": r["variante"], "modo": r["modo"], "N": r["N"],
                     "pasos": r["pasos"], "trabajadores": r["trabajadores"],
                     "casillas_interiores_por_trabajador": (r["N"]-2)**2 / r["trabajadores"],
                     "t_s": r["t_mediana"], "eficiencia_debil": tbase / r["t_mediana"]})
    escribe_csv(out / "debil.csv", weak)
    def weak_plot(ax, mode):
        for version in ["omp", "mpi"]:
            p = [r for r in weak if r["version"] == version and r["modo"] == mode]
            ax.plot([r["trabajadores"] for r in p], [r["t_s"] for r in p], "o-", label=version)
        ax.set(xlabel="Trabajadores", ylabel="Tiempo (s)")
        ax.legend()
    figure("debil.png", weak_plot)

    communication = [{"modo": r["modo"], "N": r["N"], "pasos": r["pasos"],
                      "procesos": r["trabajadores"], "t_s": r["t_mediana"],
                      "comunicacion_pct": 100*r["frac_comunicacion"],
                      "t_comm_max_s": r["t_comunicacion_max"]}
                     for r in selected("comunicacion")]
    escribe_csv(out / "comunicacion.csv", communication)
    def comm_plot(ax, mode):
        for N in [2048, 8192]:
            p = [r for r in communication if r["N"] == N and r["modo"] == mode]
            ax.plot([r["procesos"] for r in p], [r["comunicacion_pct"] for r in p], "o-", label=f"N={N}")
        ax.set(xlabel="Procesos", ylabel="Tiempo medio en comunicación (%)", ylim=(0, 100))
        ax.legend()
    figure("comunicacion.png", comm_plot)

    comparison = []
    gpu = []
    for r in selected("comparacion"):
        comparison.append({"version": r["variante"], "modo": r["modo"], "N": r["N"],
                           "pasos": r["pasos"], "trabajadores": r["trabajadores"], "t_s": r["t_mediana"]})
        if r["variante"] == "gpu":
            total = r["subida_ms"] + r["kernel_ms"] + r["bajada_ms"]
            if abs(total/1000-r["t_mediana"]) > 2e-6:
                raise RuntimeError("El desglose CUDA no coincide con su repetición total.")
            gpu.append({"modo": r["modo"], "N": r["N"], "pasos": r["pasos"],
                        "subida_ms": r["subida_ms"], "kernel_ms": r["kernel_ms"], "bajada_ms": r["bajada_ms"],
                        "total_ms": total, "transferencia_pct": 100*(r["subida_ms"]+r["bajada_ms"])/total,
                        "lanzamiento_estimado_us": 1000*r["kernel_ms"]/r["pasos"]})
    for r in selected("referencias"):
        if r["N"] in [32, 128, 512, 1024, 2048, 4096, 8192]:
            comparison.append({"version": "sec", "modo": r["modo"], "N": r["N"],
                               "pasos": r["pasos"], "trabajadores": 1, "t_s": r["t_mediana"]})
    escribe_csv(out / "comparacion.csv", comparison)
    escribe_csv(out / "gpu_fases.csv", gpu)
    def comparison_plot(ax, mode):
        for version in ["sec", "omp", "mpi", "gpu"]:
            p = sorted([r for r in comparison if r["modo"] == mode and r["version"] == version], key=lambda r:r["N"])
            ax.plot([r["N"] for r in p], [r["t_s"] for r in p], "o-", label=version)
        ax.set(xscale="log", yscale="log", xlabel="N", ylabel="Tiempo (s), GPU con transferencias")
        ns = sorted({r["N"] for r in comparison})
        ax.set_xticks(ns, [str(n) for n in ns], rotation=25)
        ax.legend()
    figure("comparacion.png", comparison_plot)
    def phases_plot(ax, mode):
        p = [r for r in gpu if r["modo"] == mode and r["N"] >= 512]
        x = np.arange(len(p))
        bottom = np.zeros(len(p))
        for field in ["subida_ms", "kernel_ms", "bajada_ms"]:
            values = np.array([r[field] for r in p])
            label = {"subida_ms": "Subida", "kernel_ms": "Cálculo", "bajada_ms": "Bajada"}[field]
            ax.bar(x, values, bottom=bottom, label=label)
            bottom += values
        ax.set_xticks(x, [str(r["N"]) for r in p])
        ax.set(xlabel="N", ylabel="Tiempo (ms)")
        ax.legend()
    figure("gpu_fases.png", phases_plot)
    geometry = [{"modo": r["modo"], "bx": r["bx"], "by": r["by"], "N": r["N"],
                 "pasos": r["pasos"], "total_s": r["t_mediana"], "kernel_ms": r["kernel_ms"]}
                for r in selected("geometria")]
    escribe_csv(out / "geometria.csv", geometry)
    def geometry_plot(ax, mode):
        p = [r for r in geometry if r["modo"] == mode]
        ax.bar([f"{r['bx']}×{r['by']}" for r in p], [r["kernel_ms"] for r in p])
        ax.set(xlabel="Bloque", ylabel="Tiempo del kernel (ms)")
        ax.tick_params(axis="x", rotation=25)
    figure("geometria.png", geometry_plot)

    cpu_bw = max(float(r["stdout"].strip().split(",")[9]) for r in records if r["grupo"] == "stream_cpu")
    gpu_bw = max(float(r["stdout"].strip().split(",")[7]) for r in records if r["grupo"] == "stream_gpu")
    cpu_compute = max(float(r["stdout"].strip().split(",")[3]) for r in records if r["grupo"].startswith("techo_cpu_"))
    gpu_compute = max(float(r["stdout"].strip().split(",")[5]) for r in records if r["grupo"].startswith("techo_gpu_"))
    points = []
    for version, platform, byte_count in [("omp", "CPU", 12), ("gpu", "GPU", 8)]:
        for mode, ops in [(0, 5), (1, 33)]:
            row = next(r for r in selected("comparacion") if r["N"] == 8192 and r["variante"] == version and r["modo"] == mode)
            t = row["kernel_ms"]/1000 if version == "gpu" else row["t_mediana"]
            points.append({"nombre": f"{platform}, modo {mode}", "plataforma": platform,
                           "ops": ops, "bytes": byte_count,
                           "version": version, "trabajadores_o_hilos_bloque": row["trabajadores"],
                           "gops": ops*(8192-2)**2*row["pasos"]/t/1e9})
    double = next(r for r in selected("precision") if r["N"] == 8192 and r["variante"] == "double")
    points.append({"nombre": "CPU, modo 0, double", "plataforma": "CPU", "ops": 5, "bytes": 24,
                   "version": "sec_double", "trabajadores_o_hilos_bloque": 1,
                   "gops": 5*(8192-2)**2*300/double["t_mediana"]/1e9})
    scalar_float = next(r for r in selected("precision") if r["N"] == 8192 and r["variante"] == "sec")
    points.append({"nombre": "CPU, modo 0, secuencial float", "plataforma": "CPU", "ops": 5, "bytes": 12,
                   "version": "sec_float", "trabajadores_o_hilos_bloque": 1,
                   "gops": 5*(8192-2)**2*300/scalar_float["t_mediana"]/1e9})
    roof = {"techos": {"CPU": {"bw": cpu_bw, "compute": cpu_compute},
                       "GPU": {"bw": gpu_bw, "compute": gpu_compute}}, "puntos": points}
    diagnosis = []
    for point in points:
        limits = roof["techos"][point["plataforma"]]
        intensity = point["ops"]/point["bytes"]
        memory_roof = intensity*limits["bw"]
        limit = min(memory_roof, limits["compute"])
        fraction = point["gops"]/limit
        compatible = "memoria" if memory_roof < limits["compute"] else "calculo"
        diagnosis.append({"punto": point["nombre"], "intensidad": intensity,
                          "GOP_s": point["gops"], "techo_GOP_s": limit,
                          "ancho_banda_efectivo_GB_s": point["gops"]/intensity,
                          "porcentaje_del_techo": 100*fraction,
                          "techo_limitante_del_modelo": compatible})
    escribe_csv(out / "roofline_diagnostico.csv", diagnosis)
    (out / "roofline.json").write_text(json.dumps(roof, indent=2))
    subprocess.run([sys.executable, Path(__file__).with_name("Lab2_ej6_roofline.py"),
                    "--datos", out / "roofline.json", "--salida", out / "roofline.png"], check=True)

    gaps = []
    for mode in [0, 1]:
        for version, worker in [("omp", 24), ("mpi", 12)]:
            speedup = next(r["speedup"] for r in strong if r["modo"] == mode and r["version"] == version and r["trabajadores"] == worker)
            hardware = next(r["speedup"] for r in ceiling if r["trabajadores"] == worker)
            gap = worker-speedup
            gaps.append({"modo": mode, "version": version, "trabajadores": worker,
                         "speedup": speedup, "techo": hardware, "ideal_menos_techo": worker-hardware,
                         "techo_menos_programa": hardware-speedup,
                         "hardware_pct_del_hueco": 100*(worker-hardware)/gap,
                         "programa_pct_del_hueco": 100*(hardware-speedup)/gap})
    escribe_csv(out / "descomposicion_hueco.csv", gaps)
    recommendation = []
    for mode in [0, 1]:
        for N in sorted({r["N"] for r in comparison}):
            p = [r for r in comparison if r["modo"] == mode and r["N"] == N]
            if len(p) != 4:
                raise RuntimeError("Falta alguna versión en la comparación.")
            winner = min(p, key=lambda r:r["t_s"])
            cpu = min((r for r in p if r["version"] != "gpu"), key=lambda r:r["t_s"])
            g = next(r for r in p if r["version"] == "gpu")
            recommendation.append({"modo": mode, "N": N, "ganador": winner["version"],
                                   "mejor_cpu": cpu["version"], "cpu_s": cpu["t_s"], "gpu_s": g["t_s"],
                                   "ventaja_gpu_frente_mejor_cpu": cpu["t_s"]/g["t_s"]})
    escribe_csv(out / "recomendacion.csv", recommendation)
    verification = next(r["stdout"] for r in records if r["grupo"] == "verificacion")
    (out / "verificacion.txt").write_text(verification, encoding="utf-8")
    signatures = []
    for line in verification.splitlines():
        fields = line.split(maxsplit=8)
        if len(fields) == 9 and fields[0] in ("sec", "omp", "mpi", "cuda"):
            signatures.append({
                "version": fields[0], "modo": int(fields[1]), "trabajadores": int(fields[2]),
                "suma": float(fields[3]), "suma_cuadrados": float(fields[4]),
                "norma_euclidea": float(fields[4])**.5, "maxabs": float(fields[5]),
                "error_relativo_firma": float(fields[6]), "diferencia_campo": float(fields[7]),
                "veredicto": fields[8],
            })
    if len(signatures) != 16:
        raise RuntimeError("La tabla de verificación está incompleta.")
    escribe_csv(out / "verificacion.csv", signatures)
    parts = [
        "# Resultados de TermoHPC II en server-ia",
        "Campaña real del 10 de diciembre de 2026. CPU AMD Ryzen 5 5600X, 6 núcleos y 12 hilos; "
        "GPU NVIDIA GeForce RTX 3060 de 12 GiB. Las cifras de los borradores del portátil de los compañeros pertenecen a otro equipo.",
        "## Método y reproducibilidad",
        "Una ejecución de calentamiento y cinco repeticiones medidas por configuración. Se usa la mediana. "
        "Las excepciones de los microbenchmarks constan en registros.jsonl. "
        "Modo 0 con 200 pasos y modo 1 con 50 en fuerte, débil y comparación. "
        "El ensayo de precisión conserva los 300 pasos del enunciado. "
        "OMP_PLACES=cores, OMP_PROC_BIND=spread y MPI con --bind-to none. "
        "OpenMP llega a 24 hilos y MPI a 12 procesos aunque la máquina tiene 12 procesadores lógicos. "
        "La ficha completa, las versiones y los hashes están en entorno.json y fuentes_sha256.json.",
        "Los relojes CPU incluyen la inicialización de las dos mallas dentro de la función Jacobi. "
        "Los eventos GPU cubren dos subidas, todas las iteraciones y una bajada, excluyendo inicialización host "
        "y reservas. Esta asimetría favorece la GPU en trabajos pequeños y se declara al interpretar el cruce. "
        "Las fases publicadas pertenecen a la misma repetición mediana del tiempo total.",
        "## Ejercicio 1",
        "Predicción previa del cociente double/float por tráfico de datos: aproximadamente 2.",
        tabla(precision), tabla([r for r in base_rows if (r['modo']==0 and r['N']>=1024) or (r['modo']==1 and r['N']==1024)]),
        "El caso trivial de 8×8 con un paso da u[1,1]=40, u[1,3]=40 y u[2,3]=20. Campo completo en trivial.json.",
        "La diferencia al usar OpenMP con un hilo se obtiene comparando fuerte.csv (omp, un trabajador) con t_base_s. "
        "Puede incluir ruido y cambios de inicialización además del coste de la región paralela.",
        "## Ejercicio 2",
        "Tolerancia de firma relativa 1e-5 y de campo absoluta 1e-3 grados, declaradas antes de ejecutar. "
        "CPU y GPU modo 0 exigen diferencia de campo exactamente cero. "
        "La norma euclídea es sqrt(norma2); la salida C guarda la suma de cuadrados para poder reducirla por MPI. "
        "Los campos se acumulan en double. Ver verificacion.txt y campos_gpu.json.",
        tabla(signatures),
        "## Ejercicio 3", tabla(communication), "![Comunicación](comunicacion.png)",
        "La fracción es suma(t_comm)/suma(t_total) entre procesos y corresponde a la repetición mediana. "
        "Incluye esperas a los vecinos. El tiempo total publicado es el máximo entre procesos.",
        "## Ejercicio 4", tabla(gpu), "![Fases GPU](gpu_fases.png)",
        "En N=32 el tiempo del kernel dividido entre los pasos estima el coste por lanzamiento más el pequeño kernel "
        "y el despacho host; es una cota experimental, no un lanzamiento vacío aislado.",
        tabla(geometry), "![Geometría](geometria.png)",
        "La campaña usa 32×8 para la comparación común. La tabla permite valorar cuánto cambia al elegir otro bloque. "
        "expf es el camino por defecto y __expf se verifica por separado en campos_gpu.json.",
        "## Ejercicio 5", tabla(strong), "![Fuerte](fuerte.png)", "![Eficiencia](eficiencia.png)",
        tabla(weak), "![Débil](debil.png)",
        "En débil N=round(512*sqrt(P)). Se publica el número de casillas interiores por trabajador. "
        "Al crecer N cambia también la relación con las cachés, y todos comparten la misma memoria física.",
        tabla(gaps),
        "El techo de aritmética es una referencia empírica del hardware, no una cota matemática de cualquier programa. "
        "Las diferencias negativas, si aparecen, se conservan para mostrar esa limitación.",
        "## Ejercicio 6",
        "Se conserva el convenio declarado en el proyecto: 5 y 33 operaciones equivalentes por casilla, "
        "con 3 por exponencial y acumulación inicial desde cero. El código escalar escrito contiene 4 "
        "operaciones en modo 0 y 19 más cuatro exponenciales en modo 1; los GOP/s del convenio son una métrica "
        "equivalente y no un recuento de instrucciones de hardware.",
        "Para coherencia de tráfico se incluyen lecturas de write-allocate en CPU: 12 bytes/casilla float "
        "y 24 double, techo CPU de la tríada contando 16 bytes/elemento. GPU usa 8 bytes/casilla y "
        "12 bytes/elemento de la tríada. Es tráfico modelado bajo reutilización de filas, no contadores DRAM.",
        tabla([{"plataforma": k, "memoria_GB_s": v["bw"], "calculo_GFLOP_s": v["compute"]} for k,v in roof["techos"].items()]),
        tabla(points), tabla(diagnosis), "![Roofline](roofline.png)",
        f"Razón bruta entre anchos de banda GPU/CPU: {gpu_bw/cpu_bw:.3f}. "
        f"Con el convenio físico usado aquí (12 bytes/casilla en CPU frente a 8 en GPU), "
        f"la predicción para el cálculo sin transferencias es (BW_GPU/BW_CPU)*(12/8) = "
        f"{gpu_bw/cpu_bw*1.5:.3f} veces. "
        "Contrastar con recomendacion.csv, que incluye transferencias. "
        "Los techos se miden con programas independientes y no se importan de una ficha técnica. "
        "La exponencial y las llamadas a biblioteca pueden limitar un punto por debajo de ambos techos.",
        "## Ejercicio 7", tabla(recommendation), "![Cuatro versiones](comparacion.png)",
        "El ganador se elige entre cuatro versiones verificadas. El número de trabajadores de cada modo se "
        "elige en el barrido fuerte de N=2048 y se conserva para el barrido de tamaños. No es una búsqueda "
        "exhaustiva del óptimo por N. Las discrepancias y los cruces son resultados del equipo y de estas cargas.",
        "En modo 0 el cruce observado no es monótono: la GPU gana en N=512, OpenMP vuelve a ganar en N=1024, "
        "y la GPU gana en los tres tamaños medidos desde N=2048. No se debe resumir como un único umbral "
        "a partir de 512. En modo 1 la GPU gana en todos los tamaños medidos, incluido N=32, bajo el alcance "
        "del cronómetro descrito al principio.",
        "## Archivos de evidencia",
        resumen_sanitizer(out),
        "registros.jsonl conserva comandos, fechas UTC, códigos de salida, stdout y stderr. medidas.csv contiene "
        "las salidas numéricas y las tablas derivadas se regeneran con analizar_campana.py. "
        "Los binarios y campos grandes se conservan en el directorio remoto indicado en los registros. "
        "Este material proporciona las medidas para preparar el PDF y las conclusiones del equipo.",
    ]
    (out / "RESULTADOS.md").write_text("\n\n".join(parts)+"\n", encoding="utf-8")
    print(f"Tablas y figuras en {out}")


if __name__ == "__main__":
    main()
