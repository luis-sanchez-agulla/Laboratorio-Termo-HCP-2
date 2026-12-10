#!/usr/bin/env python3
"""Campaña TermoHPC II en Linux. Reanuda desde registros.jsonl sin repetir medidas."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from datetime import datetime, timezone

import numpy as np
from Lab2_ej2_verifica import parsea, firma_ok, TOL_FIRMA, TOL_CAMPO, dif_max

ROOT = Path(__file__).resolve().parent
REPS = 5
OMP = [1, 2, 4, 6, 8, 12, 16, 24]
MPI = [1, 2, 4, 6, 8, 12]
ENV = {**os.environ, "OMP_PLACES": "cores", "OMP_PROC_BIND": "spread",
       "OMP_DYNAMIC": "FALSE", "LC_ALL": "C"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    out = args.salida.resolve()
    out.mkdir(parents=True, exist_ok=True)
    history = out / "registros.jsonl"
    records = {}
    if history.exists():
        for line in history.read_text().splitlines():
            record = json.loads(line)
            if record["returncode"] == 0:
                records[(record["grupo"], tuple(record["comando"]))] = record

    def run(group, command, timeout=1800):
        command = [str(x) for x in command]
        key = (group, tuple(command))
        if key in records:
            return records[key]["stdout"].strip()
        print(group, " ".join(command), flush=True)
        start = datetime.now(timezone.utc).isoformat()
        result = subprocess.run(command, cwd=ROOT, env=ENV, text=True,
                                capture_output=True, timeout=timeout)
        record = {"grupo": group, "comando": command, "inicio_utc": start,
                  "fin_utc": datetime.now(timezone.utc).isoformat(),
                  "returncode": result.returncode, "stdout": result.stdout,
                  "stderr": result.stderr}
        with history.open("a") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        if result.returncode != 0:
            raise RuntimeError(f"Fallo en {group}: {result.stderr}\n{result.stdout}")
        records[key] = record
        return result.stdout.strip()

    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in ROOT.iterdir() if p.suffix in (".c", ".cu", ".h", ".py") or p.name == "Makefile"}
    manifest = out / "fuentes_sha256.json"
    if manifest.exists() and json.loads(manifest.read_text()) != sources:
        raise RuntimeError("Las fuentes han cambiado. Usa otra carpeta de resultados.")
    manifest.write_text(json.dumps(sources, indent=2))
    metadata = out / "entorno.json"
    if not metadata.exists():
        tools = {}
        for name, cmd in {
            "host": ["hostname"], "sistema": ["uname", "-a"], "cpu": ["lscpu"],
            "memoria": ["free", "-h"], "gcc": ["gcc", "--version"],
            "host_cuda": ["g++-12", "--version"], "cuda": ["nvcc", "--version"],
            "mpi": ["mpirun", "--version"], "gpu": ["nvidia-smi"],
            "carga": ["uptime"],
        }.items():
            tools[name] = subprocess.check_output(cmd, text=True)
        metadata.write_text(json.dumps({
            "fecha_utc": datetime.now(timezone.utc).isoformat(), "herramientas": tools,
            "reps": REPS, "agregacion": "mediana", "calentamientos": 1,
            "OMP_PLACES": ENV["OMP_PLACES"], "OMP_PROC_BIND": ENV["OMP_PROC_BIND"],
            "MPI_bind_to": "none", "precision": "float salvo ensayo double",
            "pasos_modo0": 200, "pasos_modo1": 50,
            "base_debil_N": 512, "fuerte_N": 2048,
            "stream_elementos": 67108864,
        }, ensure_ascii=False, indent=2))
    rows = []
    reference = {}

    def measure(group, version, N, steps, mode, workers=1, bx=32, by=8, extra=()):
        if version == "mpi":
            cmd = ["mpirun", "--oversubscribe", "--bind-to", "none", "-np", workers,
                   ROOT / "Lab2_ej3", N, steps, mode, REPS, *extra]
        else:
            exe = {"sec": "Lab2_ej1", "double": "Lab2_ej1_double", "omp": "Lab2_omp",
                   "gpu": "Lab2_ej4", "gpu_rapida": "Lab2_ej4_rapido"}[version]
            config = [workers] if version == "omp" else []
            if version.startswith("gpu"):
                config = [bx, by]
            cmd = [ROOT / exe, N, steps, mode, *config, REPS, *extra]
        output = run(group, cmd)
        row = parsea(output)
        row.update(grupo=group, variante=version)
        if version.startswith("gpu"):
            extras = output.split(",")[13:]
            row.update(bx=int(extras[0]), by=int(extras[1]),
                       subida_ms=float(extras[2]), kernel_ms=float(extras[3]),
                       bajada_ms=float(extras[4]), pct_transferencia=float(extras[5]))
        elif version == "mpi":
            extras = output.split(",")[13:]
            row.update(frac_comunicacion=float(extras[0]), t_comunicacion_max=float(extras[1]))
        rows.append(row)
        print(f"  mediana {row['t_mediana']:.6f} s", flush=True)
        return row

    def base(N, steps, mode):
        key = (N, steps, mode)
        if key not in reference:
            reference[key] = measure("referencias", "sec", N, steps, mode)
        return reference[key]

    def verified(row):
        ref = base(row["N"], row["pasos"], row["modo"])
        good, _ = firma_ok(row, ref, TOL_FIRMA)
        row["firma_ok"] = int(good)
        if not good:
            raise RuntimeError(f"Firma incorrecta: {row}")
        return row

    # El arnés original verifica campos completos, repartos desiguales y repetibilidad.
    run("verificacion", ["python3", "-u", ROOT / "Lab2_ej2_verifica.py",
                         "--omitir-compilacion"])
    fields = ROOT / "campos"
    fields.mkdir(exist_ok=True)
    trivial = fields / "trivial.bin"
    measure("trivial", "sec", 8, 1, 0, extra=[trivial])
    data = np.fromfile(trivial, dtype=np.float32).reshape(8, 8)
    assert data[1, 1] == 40 and data[1, 3] == 40 and data[2, 3] == 20
    (out / "trivial.json").write_text(json.dumps({
        "N": 8, "pasos": 1, "casillas": {"1,1": 40, "1,3": 40, "2,3": 20},
        "campo": data.tolist(),
    }, indent=2))

    # Ej. 1. La carga de 300 pasos se conserva en las tres mallas y ambas precisiones.
    for N in [2048, 4096, 8192]:
        for version in ["sec", "double"]:
            measure("precision", version, N, 300, 0)
    for N in [1024, 2048, 4096, 8192]:
        base(N, 200, 0)
    base(1024, 50, 1)

    # Ej. 5. Mismo N y T dentro de cada modo, siempre contra la secuencial.
    strong = []
    for mode, steps in [(0, 200), (1, 50)]:
        for version, workers in [("omp", OMP), ("mpi", MPI)]:
            for worker in workers:
                strong.append(verified(measure("fuerte", version, 2048, steps, mode, worker)))
    best = {}
    for mode in [0, 1]:
        for version in ["omp", "mpi"]:
            candidate = min((r for r in strong if r["variante"] == version and r["modo"] == mode),
                            key=lambda r: r["t_mediana"])
            best[f"{version}_{mode}"] = candidate["trabajadores"]
    (out / "trabajadores_elegidos.json").write_text(json.dumps(best, indent=2))
    for mode, steps in [(0, 200), (1, 50)]:
        for worker in MPI:
            N = round(512 * math.sqrt(worker))
            for version in ["omp", "mpi"]:
                verified(measure("debil", version, N, steps, mode, worker))

    # Ej. 3. Fracción de comunicación en los dos tamaños y los dos modos.
    for mode, steps in [(0, 200), (1, 50)]:
        for N in [2048, 8192]:
            for worker in [1, 2, 4, 8, 12]:
                verified(measure("comunicacion", "mpi", N, steps, mode, worker))

    # Ej. 4 y 7. Las fases CUDA y la comparación completa usan los mismos T.
    for mode, steps in [(0, 200), (1, 50)]:
        for N in [32, 128, 512, 1024, 2048, 4096, 8192]:
            base(N, steps, mode)
            for version in ["omp", "mpi", "gpu"]:
                verified(measure("comparacion", version, N, steps, mode,
                                 best.get(f"{version}_{mode}", 1)))
        for bx, by in [(32, 8), (16, 16), (8, 32), (64, 4), (32, 4), (16, 8)]:
            verified(measure("geometria", "gpu", 4096, steps, mode, bx=bx, by=by))

    # Casilla a casilla con un tamaño que no encaja en el bloque y con expf rápida.
    field_rows = []
    for mode in [0, 1]:
        ref_path = fields / "ref_irregular.bin"
        ref = measure("campo_irregular", "sec", 1025, 512, mode, extra=[ref_path])
        a = np.fromfile(ref_path, dtype=np.float32)
        for version in ["gpu", "gpu_rapida"]:
            test_path = fields / f"{version}_irregular.bin"
            row = measure("campo_irregular", version, 1025, 512, mode, extra=[test_path])
            delta = dif_max(np.fromfile(test_path, dtype=np.float32), a)
            good, errors = firma_ok(row, ref, TOL_FIRMA)
            if not good or delta > TOL_CAMPO or (mode == 0 and delta != 0):
                raise RuntimeError("Campo GPU incorrecto.")
            field_rows.append({"version": version, "modo": mode, "N": 1025, "pasos": 512,
                               "dif_max": delta, "errores_firma": errors})
    (out / "campos_gpu.json").write_text(json.dumps(field_rows, indent=2))

    # Ej. 5 y 6. Techos independientes, calentados, sin desbordar acumuladores.
    for worker in list(range(1, 13)) + [16, 24]:
        run("techo_escalado", [ROOT / "Lab2_ej5_techo", 240000000, worker, REPS])
    for worker in [1, 2, 4, 6, 8, 12]:
        run("stream_cpu", [ROOT / "Lab2_stream_cpu", worker, 67108864, 10])
        for trial in range(3):
            run(f"techo_cpu_{trial}", [ROOT / "Lab2_techo_cpu", worker, 100000000])
    for hpb in [128, 256, 512]:
        run("stream_gpu", [ROOT / "Lab2_stream_gpu", 67108864, hpb, 20])
        for trial in range(3):
            run(f"techo_gpu_{trial}", [ROOT / "Lab2_techo_gpu", hpb, 256, 1000000])

    columns = list(dict.fromkeys(k for row in rows for k in row))
    with (out / "medidas.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    (out / "gpu_final.txt").write_text(subprocess.check_output(["nvidia-smi"], text=True))
    print(f"Campaña terminada: {out}", flush=True)


if __name__ == "__main__":
    main()
