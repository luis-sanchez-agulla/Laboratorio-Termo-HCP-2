"""Compila y ejecuta los estudios; solo guarda medidas obtenidas en esta maquina.
Uso: python3 ejecutar.py [--rapido] [--solo-compilar] [--repeticiones N]
Sin --rapido: configuraciones del enunciado (puede tardar varios minutos).
"""
import argparse
import csv
import io
import json
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
from datetime import datetime

ROOT = Path(__file__).resolve().parent


def run(args):
    result = subprocess.run([str(x) for x in args], cwd=ROOT, text=True,
                            stdout=subprocess.PIPE, check=True)
    return result.stdout


def positivo(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError('El numero de repeticiones debe ser positivo.')
    return value


def entorno_linux():
    """Datos visibles desde Linux/WSL; no inventa la topologia del host Windows."""
    data = {}
    for name, command in [('cpu', ['lscpu']), ('memoria', ['free', '-b']),
                          ('kernel', ['uname', '-a'])]:
        if shutil.which(command[0]):
            result = subprocess.run(command, text=True, capture_output=True)
            data[name] = result.stdout if result.returncode == 0 else result.stderr
    release = Path('/etc/os-release')
    if release.exists():
        data['distribucion'] = release.read_text(encoding='utf-8')
    if hasattr(os, 'sched_getaffinity'):
        data['cpu_permitidas'] = sorted(os.sched_getaffinity(0))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rapido', action='store_true')
    parser.add_argument('--solo-compilar', action='store_true')
    parser.add_argument('--repeticiones', type=positivo,
                        help='Repeticiones por punto: 5 en completo, 2 en rapido por defecto.')
    args = parser.parse_args()
    n, steps = (32, 8) if args.rapido else (2048, 300)
    reps = args.repeticiones if args.repeticiones is not None else (2 if args.rapido else 5)
    compiler = shutil.which('gcc')
    if not compiler:
        raise SystemExit('Se necesita GCC con soporte OpenMP en PATH.')
    binaries = ROOT / 'bin'
    binaries.mkdir(exist_ok=True)
    suffix = '.exe' if os.name == 'nt' else ''
    commands = []
    names = [f'ejercicio{i}' for i in range(1, 7)] + ['techo_maquina']
    for name in names:
        command = [compiler, '-Wall', '-Wextra', '-Werror', '-O2', '-std=c11']
        if name != 'ejercicio1':
            command.append('-fopenmp')
        command += [ROOT / f'{name}.c', ROOT / 'termo.c', '-o', binaries / (name + suffix), '-lm']
        run(command)
        commands.append([str(x) for x in command])
    if args.solo_compilar:
        print('Compilacion completa, sin avisos.')
        return
    output = ROOT / 'resultados' / datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True)
    print(f'Carpeta de resultados: {output}', flush=True)
    metadata = {
        'fecha': datetime.now().astimezone().isoformat(),
        'sistema': platform.platform(), 'procesador': platform.processor(),
        'hilos_logicos': os.cpu_count(), 'gcc': run([compiler, '--version']),
        'compilacion': commands, 'rapido': args.rapido,
        'entorno_omp': {k: v for k, v in os.environ.items() if k.startswith('OMP_')},
        'criterio': 'minimo', 'ejecuciones': [],
        'estado': 'en_curso', 'repeticiones': reps,
        'configuracion_principal': {'n': n, 'pasos': steps},
        'reloj': {'archivo': 'crono.h',
                  'funcion': 'reloj',
                  'implementacion': ('QueryPerformanceCounter' if os.name == 'nt'
                                      else 'clock_gettime(CLOCK_MONOTONIC)')},
        'detalle_ejecuciones': [],
        'fuentes': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                    for name in ['termo.h', 'termo.c', 'crono.h', 'ejecutar.py',
                                 *[f'{n}.c' for n in names]]},
    }
    if os.name == 'nt':
        metadata['hardware'] = run(['powershell', '-NoProfile', '-Command',
            'Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json'])
        metadata['memoria'] = run(['powershell', '-NoProfile', '-Command',
            '(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory'])
    elif platform.system() == 'Linux':
        metadata['linux_wsl'] = entorno_linux()
    if shutil.which('git'):
        git_head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                  text=True, capture_output=True)
        git_status = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT,
                                    text=True, capture_output=True)
        if git_head.returncode == 0:
            metadata['git_commit'] = git_head.stdout.strip()
            metadata['git_cambios_locales'] = git_status.stdout

    def guarda_entorno():
        (output / 'entorno.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')

    guarda_entorno()

    def execute(name, params, filename):
        command = [binaries / (name + suffix), *map(str, params)]
        print(f'Ejecutando {filename}...', flush=True)
        result = subprocess.run([str(x) for x in command], cwd=ROOT, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        # Guardar ambas salidas incluso si el programa termina con error.
        (output / (filename + '.verificacion.log')).write_text(result.stderr, encoding='utf-8')
        text = result.stdout
        (output / filename).write_text(text, encoding='utf-8')
        metadata['ejecuciones'].append([str(x) for x in command])
        metadata['detalle_ejecuciones'].append({'archivo': filename,
                                               'codigo_salida': result.returncode})
        if result.returncode != 0:
            metadata['estado'] = 'fallo'
            guarda_entorno()
            raise SystemExit(f'Fallo en {filename}. Revisa su .verificacion.log en {output}')
        guarda_entorno()
        return list(csv.DictReader(io.StringIO(text)))

    # La verificacion completa se ejecuta antes de cualquier tabla de tiempos.
    execute('ejercicio2', [n, steps], '02_verificacion.csv')
    # Malla pequena: las fronteras entre trozos caen en la zona caliente y el
    # resultado de la version in situ cambia con el numero de hilos.
    execute('ejercicio2', [16 if args.rapido else 256, steps], '02_verificacion_pequena.csv')
    execute('ejercicio1', [64, 100000, 'simulacion', '1e-6', 1], '01_convergencia.csv')
    reference = {}
    sizes = [16, 32, 64, 128] if args.rapido else [512, 1024, 2048, 4096]
    for size in sizes:
        row = execute('ejercicio1', [size, steps, 'medida', '1e-6', reps],
                      f'01_secuencial_{size}.csv')[0]
        reference[size, steps] = row['segundos']

    def baseline(size, count):
        if (size, count) not in reference:
            row = execute('ejercicio1', [size, count, 'medida', '1e-6', reps],
                          f'01_secuencial_{size}_{count}.csv')[0]
            reference[size, count] = row['segundos']
        return reference[size, count]

    execute('ejercicio3', [n, steps, reps, baseline(n, steps)], '03_fuerte_grande.csv')
    small = 16 if args.rapido else 256
    # Igualar aproximadamente el numero de actualizaciones interiores.
    small_steps = round(steps * ((n - 2) / (small - 2)) ** 2)
    execute('ejercicio3', [small, small_steps, reps, baseline(small, small_steps)],
            '03_fuerte_pequena.csv')
    execute('ejercicio4', [16 if args.rapido else 1024, steps, reps], '04_debil.csv')
    execute('ejercicio5', [n, steps, reps, 12], '05_planificaciones.csv')
    execute('ejercicio6', [n, steps, reps, 12, baseline(n, steps)], '06_optimizaciones.csv')
    execute('techo_maquina', [10000 if args.rapido else 100000000,
                             10000 if args.rapido else 40000000, reps], 'techo_maquina.csv')
    metadata['estado'] = 'completo'
    guarda_entorno()
    if args.rapido:
        print('Prueba rapida completada. Sus tiempos no son medidas de rendimiento.')
        print(f'Resultados: {output}')
        return
    # Graficas opcionales: los CSV siempre estan disponibles.
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('CSV guardados; instala matplotlib si quieres generar las graficas.')
    else:
        def rows(name):
            with (output / name).open(encoding='utf-8') as stream:
                return list(csv.DictReader(stream))
        ceiling = rows('techo_maquina.csv')
        p = [int(r['hilos']) for r in ceiling]
        fig, ax = plt.subplots()
        for file, label in [('03_fuerte_grande.csv', 'Grande'), ('03_fuerte_pequena.csv', 'Pequena')]:
            data = rows(file)
            ax.plot(p, [float(r['speedup_absoluto']) for r in data], 'o-', label=label)
        ax.plot(p, p, '--', label='Ideal')
        ax.plot(p, [float(r['techo_speedup']) for r in ceiling], '--', label='Referencia aritmetica medida')
        ax.set(xlabel='Hilos', ylabel='Speedup absoluto')
        ax.legend(); fig.tight_layout(); fig.savefig(output / '03_speedup.png'); plt.close(fig)
        data = rows('04_debil.csv')
        fig, ax = plt.subplots()
        ax.plot(p, [float(r['segundos']) for r in data], 'o-')
        ax.axhline(float(data[0]['segundos']), linestyle='--', label='Ideal')
        ax.set(xlabel='Hilos', ylabel='Tiempo (s)'); ax.legend()
        fig.tight_layout(); fig.savefig(output / '04_debil.png'); plt.close(fig)
        data = rows('05_planificaciones.csv')
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar([r['planificacion'] + ',' + r['trozo'] for r in data], [float(r['segundos']) for r in data])
        ax.set(xlabel='Planificacion, filas por trozo', ylabel='Tiempo (s)')
        ax.tick_params(axis='x', rotation=45)
        fig.tight_layout(); fig.savefig(output / '05_planificaciones.png'); plt.close(fig)
    print(f'Resultados: {output}')


if __name__ == '__main__':
    main()