#!/usr/bin/env python3
"""Comprobaciones CUDA posteriores a la campaña, registradas con sus comandos."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


def bibliotecas_sanitizer(executable, requested, temporary):
    """Reúne bibliotecas y lanzadores cuando la distribución los separa."""
    candidates = ([requested] if requested else [
        executable.parent, executable.parent.parent / "compute-sanitizer",
        Path("/usr/lib/nvidia-cuda-toolkit/compute-sanitizer"),
    ])
    libraries = next((p.resolve() for p in candidates
                      if (p / "libsanitizer-collection.so").is_file()), None)
    if libraries is None:
        raise RuntimeError("No se encuentran las bibliotecas. Indica --injection-path.")
    helpers = []
    for name in ["TreeLauncherSubreaper", "TreeLauncherTargetLdPreloadHelper"]:
        locations = [libraries / name, executable.parent / name]
        if shutil.which(name):
            locations.append(Path(shutil.which(name)))
        helper = next((p.resolve() for p in locations if os.access(p, os.X_OK)), None)
        if helper is None:
            raise RuntimeError(f"No se encuentra el auxiliar ejecutable {name}.")
        helpers.append(helper)
    if all(os.access(libraries / p.name, os.X_OK) for p in helpers):
        return libraries
    # --injection-path también determina dónde se buscan estos ejecutables.
    # No basta con añadir las bibliotecas a LD_LIBRARY_PATH.
    for source in [*libraries.glob("*.so"), *helpers]:
        (temporary / source.name).symlink_to(source)
    return temporary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--sanitizer", default="compute-sanitizer")
    parser.add_argument("--injection-path", type=Path)
    parser.add_argument("--solo-sanitizer", action="store_true",
                        help="Omite los tres ensayos largos de aritmética GPU.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    out = args.salida.resolve()
    if not (out / "medidas.csv").is_file():
        raise SystemExit("Primero debe terminar la campaña principal.")
    found = shutil.which(args.sanitizer)
    if found is None:
        raise SystemExit(f"No se encuentra {args.sanitizer}.")
    executable = Path(found).resolve()
    with tempfile.TemporaryDirectory(prefix="termohpc-sanitizer-") as temporary:
        libraries = bibliotecas_sanitizer(executable, args.injection_path, Path(temporary))
        ejecutar(args, root, out, executable, libraries)


def ejecutar(args, root, out, executable, libraries):
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(libraries) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    version = subprocess.run([str(executable), "--version"], check=True,
                             capture_output=True, text=True).stdout.strip()
    summary = {"fecha_utc": datetime.now(timezone.utc).isoformat(),
               "version": version, "ejecutable": str(executable),
               "bibliotecas": {p.name: str(p.resolve()) for p in libraries.glob("*")
                               if p.is_file()},
               "fuentes_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                                   for name in ["validar_gpu.py", "Lab2_ej4.cu", "heat.c", "heat.h"]},
               "binarios_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                                    for name in ["Lab2_ej4", "Lab2_ej4_rapido"]},
               "pruebas": []}
    tasks = []
    for tool in ["memcheck", "initcheck"]:
        for variant, binary in [("preciso", "Lab2_ej4"), ("rapido", "Lab2_ej4_rapido")]:
            for mode in [0, 1]:
                for size in [65, 1025]:
                    command = [str(executable), "--tool", tool, "--injection-path", str(libraries),
                               "--error-exitcode", "99"]
                    if tool == "memcheck":
                        command += ["--leak-check", "full"]
                    command += [str(root / binary), str(size), "9", str(mode), "32", "8", "1"]
                    tasks.append((f"{tool}_{variant}_modo{mode}_n{size}", command))
    if not args.solo_sanitizer:
        for trial in range(3):
            tasks.append((f"techo_gpu_largo_{trial}", [str(root / "Lab2_techo_gpu"),
                           "256", "256", "20000000"]))
    for name, command in tasks:
        print(name, " ".join(command), flush=True)
        start = datetime.now(timezone.utc).isoformat()
        try:
            result = subprocess.run(command, cwd=root, env=env, text=True,
                                    capture_output=True, timeout=180)
        except subprocess.TimeoutExpired as error:
            def texto(value):
                return value.decode(errors="replace") if isinstance(value, bytes) else value or ""
            result = subprocess.CompletedProcess(command, 124, texto(error.stdout),
                                                 texto(error.stderr) + "\nTimeout de 180 s.\n")
        record = {"grupo": name, "comando": command, "inicio_utc": start,
                  "fin_utc": datetime.now(timezone.utc).isoformat(),
                  "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
        with (out / "registros.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")
        (out / f"{name}.txt").write_text(result.stdout+result.stderr, encoding="utf-8")
        if result.returncode != 0 and not name.startswith(("memcheck", "initcheck")):
            raise RuntimeError(result.stdout+result.stderr)
        if name.startswith(("memcheck", "initcheck")):
            correct = result.returncode == 0 and bool(re.search(
                r"^========= ERROR SUMMARY: 0 errors\s*$", result.stdout+result.stderr, re.MULTILINE))
            summary["pruebas"].append({"nombre": name, "returncode": result.returncode,
                                       "correcto": correct})
            print("CORRECTO" if correct else "FALLO: se conserva el error.", flush=True)
    summary["correcto"] = bool(summary["pruebas"]) and all(p["correcto"] for p in summary["pruebas"])
    (out / "sanitizer.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    if not summary["correcto"]:
        raise SystemExit("La validación de memoria GPU no ha pasado. Consulta sanitizer.json.")
    print("Validación GPU terminada.", flush=True)


if __name__ == "__main__":
    main()
