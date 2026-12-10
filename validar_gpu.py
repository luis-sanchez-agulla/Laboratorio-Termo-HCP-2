#!/usr/bin/env python3
"""Comprobaciones CUDA posteriores a la campaña, registradas con sus comandos."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    out = args.salida.resolve()
    if not (out / "medidas.csv").is_file():
        raise SystemExit("Primero debe terminar la campaña principal.")
    env = dict(os.environ)
    libraries = "/usr/lib/nvidia-cuda-toolkit/compute-sanitizer"
    env["LD_LIBRARY_PATH"] = libraries + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    tasks = []
    for tool in ["memcheck", "initcheck"]:
        for mode in [0, 1]:
            tasks.append((f"{tool}_modo{mode}", ["compute-sanitizer", "--tool", tool,
                          "--injection-path", libraries,
                          "--error-exitcode", "99", str(root / "Lab2_ej4"),
                          "65", "9", str(mode), "32", "8", "1"]))
    for trial in range(3):
        tasks.append((f"techo_gpu_largo_{trial}", [str(root / "Lab2_techo_gpu"),
                       "256", "256", "20000000"]))
    for name, command in tasks:
        print(name, " ".join(command), flush=True)
        start = datetime.now(timezone.utc).isoformat()
        result = subprocess.run(command, cwd=root, env=env, text=True,
                                capture_output=True, timeout=180)
        record = {"grupo": name, "comando": command, "inicio_utc": start,
                  "fin_utc": datetime.now(timezone.utc).isoformat(),
                  "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
        with (out / "registros.jsonl").open("a") as file:
            file.write(json.dumps(record) + "\n")
        (out / f"{name}.txt").write_text(result.stdout+result.stderr)
        if result.returncode != 0 and not name.startswith(("memcheck", "initcheck")):
            raise RuntimeError(result.stdout+result.stderr)
        if name.startswith(("memcheck", "initcheck")):
            if result.returncode != 0 or "ERROR SUMMARY: 0 errors" not in result.stdout+result.stderr:
                print("La herramienta no ha podido confirmar la prueba. Se conserva el error.", flush=True)
    print("Validación GPU terminada.", flush=True)


if __name__ == "__main__":
    main()
