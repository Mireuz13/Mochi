"""Banco espejo con un solo `worker --vigilar` tibio, como en producción: las 8 tareas de a una.

Uso: python3 scripts/banco_tibio.py ETIQUETA [REPETICIONES]. Necesita PolyStrata en :8080 y el
banco de `bench_perfiles`. Guarda el JSON en ~/.cache/harness-vivo/ensayos/banco-tibio/."""
import json, sys, tempfile, time, sqlite3, subprocess, os, signal
from pathlib import Path
sys.path.insert(0, os.environ.get('BENCH_PERFILES', str(Path.home() / 'ai/flint-ft/mejora-codigo-modelos/inkling-brevedad/bench_perfiles')))
import comparar_harness_vivo_vs_lite as b

etiqueta = sys.argv[1]; reps = int(sys.argv[2]) if len(sys.argv) > 2 else 1
# MOTOR_URL permite medir un candidato servido en otro puerto (por defecto, producción en :8080).
motor_url = os.environ.get('MOTOR_URL', b.MAIN_ENGINE)
model_id = b.api(motor_url, '/v1/models', timeout=5)['data'][0]['id']
salida = Path.home() / '.cache/harness-vivo/ensayos/banco-tibio'; salida.mkdir(parents=True, exist_ok=True)
base = b.OUT_DIR / '_sandbox_runs'; base.mkdir(parents=True, exist_ok=True)
filas = []
for rep in range(reps):
    with tempfile.TemporaryDirectory(prefix='tibio_', dir=str(base)) as tmp:
        tmp = Path(tmp); db = tmp / 'estado.sqlite'
        os.umask(0o077)
        # El banco nunca escribe en la experiencia ni en el núcleo del usuario: corre aislado.
        env = {**os.environ, 'HARNESS_VIVO_LAYA_ONNX': str(b.LAYA_ONNX), 'HARNESS_VIVO_MEMORIA_ONNX': str(b.E5_ONNX),
               'HARNESS_VIVO_EXPERIENCIA': '', 'HARNESS_VIVO_NUCLEO': ''}
        # La base debe existir antes del worker: la crea el primer `iniciar`.
        tareas = b.build_tasks()
        worker = None
        for task in tareas:
            alias = 'b_' + task['id'].split('_')[0]
            d = tmp / task['id']; d.mkdir(); task['prep'](d)
            motor = json.dumps({'tipo': 'polystrata', 'url': f'{motor_url}/v1', 'modelo': model_id})
            b.hv_cmd(db, 'iniciar', alias, '--proyecto', str(d), '--motor', motor, '--bash')
            if task.get('memoria_previa'):
                b.hv_cmd(db, 'recordar', alias, *task['memoria_previa'])
            if task.get('comando_registrado'):
                nom, cmd, desc = task['comando_registrado']; b.hv_cmd(db, 'herramienta', alias, nom, cmd, '--descripcion', desc)
            ses = json.loads(b.hv_cmd(db, 'sesion', alias))['id']
            if task.get('hechos_temporales'):
                with sqlite3.connect(db) as sql:
                    now = int(time.time()); semilla = 'semilla-' + alias
                    sql.execute("INSERT INTO tareas(id,sesion,objetivo,estado,paso,max_pasos,reintentos,max_reintentos,disponible,limite) VALUES (?,?,?,?,1,1,0,0,?,?)", (semilla, ses, 'Registro histórico de tarifas', 'completa', now, now + 3600))
                    sql.execute("INSERT INTO eventos(sesion,tarea,tipo,contenido,fecha) VALUES (?,?,?,?,?)", (ses, semilla, 'usuario', 'Tarifas históricas oficiales del servicio.', now))
                    ev = sql.execute('SELECT last_insert_rowid()').fetchone()[0]; sql.commit()
                for clave, asunto, valor, desde in task['hechos_temporales']:
                    b.hv_cmd(db, 'hecho', 'registrar', ses, clave, '--asunto', asunto, '--valor', valor, '--desde', desde, '--evidencia', str(ev))
            if worker is None:
                worker = subprocess.Popen([str(b.HARNESS_VIVO), '--estado', str(db), 'worker', '--vigilar', '--plazo-segundos', '90'], env=env, stdout=subprocess.DEVNULL, stderr=open(tmp / 'worker.log', 'w'))
                time.sleep(0.2)
            args = ['encolar', ses, task['prompt'], '--pasos', '12', '--reintentos', '0', '--horas', '1']
            if task.get('comando_registrado'):
                args += ['--requiere-herramienta', f"comando.{task['comando_registrado'][0]}"]
            t0 = time.perf_counter()
            tid = json.loads(b.hv_cmd(db, *args))['id']
            while True:
                est = json.loads(b.hv_cmd(db, 'estado', tid))
                if est.get('estado') in ('completa', 'fallida', 'cancelada'):
                    break
                time.sleep(0.05)
            dt = round(time.perf_counter() - t0, 2)
            with sqlite3.connect(f'file:{db}?mode=ro', uri=True) as sql:
                decs = [json.loads(c) for (c,) in sql.execute("SELECT contenido FROM eventos WHERE tarea=? AND tipo='decision' ORDER BY id", (tid,))]
                tools = [json.loads(c).get('nombre') for (c,) in sql.execute("SELECT contenido FROM eventos WHERE tarea=? AND tipo IN ('herramienta','fallo_herramienta') ORDER BY id", (tid,))]
            ok = bool(task['check'](est.get('resultado') or '', d)) and est.get('estado') == 'completa'
            out = sum(int((x.get('ajuste_modelo') or {}).get('salida_reportada') or 0) for x in decs)
            filas.append({'rep': rep, 'id': task['id'], 'ok': ok, 't_s': dt, 'llamadas': len(decs), 'tok_out': out, 'herramientas': tools,
                          'pasos': [{k: x.get(k) for k in ('razonamiento','tope_razonamiento','selector_ms','tiempos','ajuste_modelo','fuente')} for x in decs]})
            print(f"{rep} {task['id']:28} ok={ok} t={dt:6}s ll={len(decs)} out={out} tools={tools}", flush=True)
        worker.send_signal(signal.SIGTERM); worker.wait(timeout=10)
(salida / f'{etiqueta}.json').write_text(json.dumps(filas, ensure_ascii=False, indent=1))
print(f"TOTAL {etiqueta}: {sum(r['ok'] for r in filas)}/{len(filas)} ok, {round(sum(r['t_s'] for r in filas),2)} s, {sum(r['llamadas'] for r in filas)} llamadas")
