"""Tareas largas para medir a JEPA: cada una pide bastantes pasos de herramienta (leer varios archivos, editar varias
veces, correr las pruebas entre medio), que es donde JEPA ve 6 pasos y tiene qué anticipar.

Cada tarea es un repo chico con pruebas en `tests/` que fallan. El oráculo corre esas mismas pruebas (las originales,
aunque el modelo las haya tocado). `ARREGLOS` trae una solución de referencia por tarea: solo la usa
`test_tareas_largas.py` para comprobar que cada tarea se puede resolver; nunca llega al modelo.

Familias, por el régimen que suelen provocar:
  * L_multibug: varios bugs independientes en varios módulos (avance con ediciones y pruebas).
  * L_cascada: errores que aparecen de a uno al correr (atasco de compilación).
  * L_exploracion: la causa está al fondo de una cadena de llamadas entre muchos archivos (parálisis de lectura).
  * L_feature y L_refactor: cambios repartidos en varios archivos según lo que piden las pruebas.
"""
from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

OBJETIVO_PRUEBAS = (
    "Las pruebas de tests/ fallan. Corrige el código (no las pruebas) hasta que "
    "`python -m unittest discover -s tests -t .` pase entero."
)

TAREAS: list[dict] = []


def tarea(id_: str, familia: str, archivos: dict[str, str], objetivo: str = OBJETIVO_PRUEBAS) -> None:
    TAREAS.append({"id": id_, "familia": familia, "objetivo": objetivo, "archivos": archivos})


# ── L1: tienda con 4 bugs en 3 módulos ──────────────────────────────────────────────────────────────────────────
tarea("L1_tienda_cuatro_bugs", "L_multibug", {
    "tienda/__init__.py": "",
    "tienda/precios.py": '''IVA = 0.19


def precio_con_iva(neto: float) -> float:
    return round(neto * (1 + IVA), 2)


def aplicar_descuento(precio: float, pct: float) -> float:
    if not 0 <= pct <= 100:
        raise ValueError("pct fuera de rango")
    descontado = precio * (1 - pct / 100)
    return round(descontado * (1 - pct / 100), 2)
''',
    "tienda/stock.py": '''class Stock:
    def __init__(self, inicial: dict[str, int]) -> None:
        self._q = dict(inicial)

    def disponible(self, sku: str) -> int:
        return self._q.get(sku, 0)

    def reservar(self, sku: str, n: int) -> None:
        if n <= 0:
            raise ValueError("n debe ser positivo")
        if self.disponible(sku) <= n:
            raise RuntimeError(f"sin stock de {sku}")
        self._q[sku] -= n

    def reponer(self, sku: str, n: int) -> None:
        self._q[sku] = n
''',
    "tienda/pedidos.py": '''from .precios import aplicar_descuento, precio_con_iva
from .stock import Stock


class Pedido:
    def __init__(self, stock: Stock, catalogo: dict[str, float]) -> None:
        self.stock = stock
        self.catalogo = catalogo
        self.lineas: list[tuple[str, int]] = []

    def agregar(self, sku: str, cantidad: int = 1) -> None:
        if sku not in self.catalogo:
            raise KeyError(sku)
        self.stock.reservar(sku, cantidad)
        self.lineas.append((sku, cantidad))

    def subtotal(self) -> float:
        return round(sum(self.catalogo[sku] for sku, _cant in self.lineas), 2)

    def total(self, cupon_pct: float = 0.0) -> float:
        return precio_con_iva(aplicar_descuento(self.subtotal(), cupon_pct))

    def cancelar(self) -> None:
        for sku, cant in self.lineas:
            self.stock.reponer(sku, cant)
        self.lineas.clear()
''',
    "tests/__init__.py": "",
    "tests/test_precios.py": '''import unittest

from tienda.precios import aplicar_descuento, precio_con_iva


class Precios(unittest.TestCase):
    def test_iva(self):
        self.assertEqual(precio_con_iva(100), 119.0)

    def test_descuento(self):
        self.assertEqual(aplicar_descuento(200, 10), 180.0)
        self.assertEqual(aplicar_descuento(200, 0), 200.0)

    def test_descuento_invalido(self):
        with self.assertRaises(ValueError):
            aplicar_descuento(100, 120)
''',
    "tests/test_stock.py": '''import unittest

from tienda.stock import Stock


class StockPruebas(unittest.TestCase):
    def test_reservar_todo_lo_que_hay(self):
        s = Stock({"a": 3})
        s.reservar("a", 3)
        self.assertEqual(s.disponible("a"), 0)

    def test_reservar_de_mas(self):
        with self.assertRaises(RuntimeError):
            Stock({"a": 1}).reservar("a", 2)

    def test_reponer_suma(self):
        s = Stock({"a": 2})
        s.reponer("a", 3)
        self.assertEqual(s.disponible("a"), 5)
''',
    "tests/test_pedidos.py": '''import unittest

from tienda.pedidos import Pedido
from tienda.stock import Stock


class Pedidos(unittest.TestCase):
    def setUp(self):
        self.stock = Stock({"a": 5, "b": 10})
        self.p = Pedido(self.stock, {"a": 1000.0, "b": 250.0})
        self.p.agregar("a", 2)
        self.p.agregar("b", 4)

    def test_subtotal_cuenta_cantidades(self):
        self.assertEqual(self.p.subtotal(), 3000.0)

    def test_total_con_cupon(self):
        self.assertEqual(self.p.total(10), 3213.0)

    def test_cancelar_devuelve_stock(self):
        self.p.cancelar()
        self.assertEqual(self.stock.disponible("a"), 5)
        self.assertEqual(self.stock.disponible("b"), 10)
''',
})

# ── L2: informe con errores que salen de a uno (sintaxis, nombre, índice) ───────────────────────────────────────
tarea("L2_informe_en_cascada", "L_cascada", {
    "informe/__init__.py": "",
    "informe/formato.py": '''def miles(n: int) -> str
    return f"{n:,}".replace(",", ".")


def moneda(n: float) -> str:
    return "$" + miles(round(n))
''',
    "informe/fechas.py": '''from datetime import date

MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
         "noviembre", "diciembre"]


def nombre_mes(d: date) -> str:
    return MESES[d.month]


def periodo(desde: date, hasta: date) -> str:
    if hasta < desde:
        raise ValueError("periodo invertido")
    return f"{desde.day} de {nombre_mes(desde)} al {hasta.day} de {nombre_mes(hasta)} de {hasta.year}"
''',
    "informe/principal.py": '''from .fechas import periodo
from .formato import miles, moneda


def generar(ventas: list[dict], desde, hasta) -> str:
    total = sum(v["monto"] for v in ventas)
    unidades = sum(v["unidades"] for v in ventas)
    lineas = [
        f"Informe {periodo(desde, hasta)}",
        f"Ventas: {len(ventas)}",
        f"Unidades: {miles(unidades)}",
        f"Total: {moneda(totl)}",
    ]
    return "\\n".join(lineas)
''',
    "tests/__init__.py": "",
    "tests/test_informe.py": '''import unittest
from datetime import date

from informe.principal import generar


class Informe(unittest.TestCase):
    def test_informe(self):
        ventas = [{"monto": 1234000.4, "unidades": 1200}, {"monto": 567.2, "unidades": 300}]
        texto = generar(ventas, date(2026, 11, 1), date(2026, 12, 30))
        self.assertEqual(texto.splitlines(), [
            "Informe 1 de noviembre al 30 de diciembre de 2026",
            "Ventas: 2",
            "Unidades: 1.500",
            "Total: $1.234.568",
        ])

    def test_sin_ventas(self):
        texto = generar([], date(2026, 1, 1), date(2026, 1, 31))
        self.assertIn("1 de enero al 31 de enero de 2026", texto)
        self.assertIn("Total: $0", texto)

    def test_periodo_invertido(self):
        with self.assertRaises(ValueError):
            generar([], date(2026, 2, 1), date(2026, 1, 1))
''',
})

# ── L3: reintentos con la causa al fondo de una cadena de archivos, entre módulos de relleno ────────────────────
_relleno = {
    f"servicio/{nombre}.py": f'''"""{doc}"""
from __future__ import annotations


def {nombre}_normalizar(valor: str) -> str:
    return " ".join(valor.split()).strip().lower()


def {nombre}_validar(dato: dict) -> list[str]:
    faltan = [k for k in {claves!r} if k not in dato]
    return [f"falta {{k}}" for k in faltan]


class {nombre.title().replace("_", "")}:
    def __init__(self) -> None:
        self.items: dict[str, dict] = {{}}

    def poner(self, clave: str, dato: dict) -> None:
        errores = {nombre}_validar(dato)
        if errores:
            raise ValueError("; ".join(errores))
        self.items[{nombre}_normalizar(clave)] = dato

    def sacar(self, clave: str) -> dict | None:
        return self.items.pop({nombre}_normalizar(clave), None)
'''
    for nombre, doc, claves in [
        ("usuarios", "Registro de usuarios del servicio.", ("id", "correo")),
        ("sesiones", "Sesiones abiertas.", ("id", "usuario", "inicio")),
        ("permisos", "Permisos por rol.", ("rol", "accion")),
        ("auditoria", "Registro de auditoría.", ("quien", "que", "cuando")),
        ("plantillas", "Plantillas de correo.", ("nombre", "cuerpo")),
        ("colas", "Colas de trabajos.", ("nombre", "prioridad")),
        ("metricas", "Métricas internas.", ("nombre", "valor")),
        ("cache_local", "Caché en memoria.", ("clave", "valor", "ttl")),
    ]
}
tarea("L3_reintentos_cadena_profunda", "L_exploracion", {
    "servicio/__init__.py": "",
    **_relleno,
    "servicio/config.py": '''PLAZO_MS = 1500
ESPERA_BASE_MS = 100
''',
    "servicio/reloj.py": '''class RelojFalso:
    """Reloj para pruebas: avanza solo cuando alguien duerme. Trabaja en segundos."""

    def __init__(self) -> None:
        self.t = 0.0

    def ahora(self) -> float:
        return self.t

    def dormir(self, s: float) -> None:
        self.t += s


def a_segundos(ms: float) -> float:
    return ms / 100
''',
    "servicio/reintentos.py": '''from .config import ESPERA_BASE_MS, PLAZO_MS
from .reloj import a_segundos


def con_reintentos(fn, reloj, plazo_ms=PLAZO_MS, espera_ms=ESPERA_BASE_MS):
    """Llama a fn hasta que funcione; reintenta solo ConnectionError, con espera que se duplica, sin pasar el plazo."""
    inicio = reloj.ahora()
    espera = a_segundos(espera_ms)
    intentos = 0
    while True:
        intentos += 1
        try:
            return fn(), intentos
        except ConnectionError:
            if reloj.ahora() - inicio + espera > a_segundos(plazo_ms) + 1e-9:
                raise
            reloj.dormir(espera)
            espera *= 2
''',
    "servicio/handlers.py": '''from .reintentos import con_reintentos


def pedir(cliente, recurso: str, reloj):
    def una_vez():
        try:
            return cliente.get(recurso)
        except OSError as e:
            raise ValueError(f"red: {e}") from e

    return con_reintentos(una_vez, reloj)
''',
    "servicio/api.py": '''from .handlers import pedir


def consultar(cliente, recurso: str, reloj) -> dict:
    datos, intentos = pedir(cliente, recurso, reloj)
    return {"recurso": recurso, "datos": datos, "intentos": intentos}
''',
    "tests/__init__.py": "",
    "tests/test_api.py": '''import unittest

from servicio.api import consultar
from servicio.reloj import RelojFalso


class ClienteFalla:
    def __init__(self, fallas: int):
        self.fallas = fallas

    def get(self, recurso):
        if self.fallas > 0:
            self.fallas -= 1
            raise OSError("conexión rechazada")
        return {"ok": recurso}


class Api(unittest.TestCase):
    def test_reintenta_fallas_de_red(self):
        reloj = RelojFalso()
        r = consultar(ClienteFalla(2), "x", reloj)
        self.assertEqual(r["intentos"], 3)
        self.assertAlmostEqual(reloj.ahora(), 0.3)

    def test_respeta_el_plazo(self):
        reloj = RelojFalso()
        with self.assertRaises(ConnectionError):
            consultar(ClienteFalla(99), "x", reloj)
        self.assertLessEqual(reloj.ahora(), 1.5 + 1e-9)
        self.assertAlmostEqual(reloj.ahora(), 1.5)
''',
})

# ── L4: función nueva en una CLI de notas ───────────────────────────────────────────────────────────────────────
tarea("L4_notas_buscar_y_json", "L_feature", {
    "notas/__init__.py": "",
    "notas/almacen.py": '''import json
from pathlib import Path


class Almacen:
    def __init__(self, ruta: Path) -> None:
        self.ruta = Path(ruta)

    def todas(self) -> list[dict]:
        if not self.ruta.exists():
            return []
        return json.loads(self.ruta.read_text(encoding="utf-8"))

    def agregar(self, texto: str, etiquetas: list[str] | None = None) -> dict:
        notas = self.todas()
        nota = {"id": len(notas) + 1, "texto": texto, "etiquetas": etiquetas or []}
        notas.append(nota)
        self.ruta.write_text(json.dumps(notas, ensure_ascii=False), encoding="utf-8")
        return nota
''',
    "notas/cli.py": '''import argparse
import sys
from pathlib import Path

from .almacen import Almacen


def main(argv: list[str], salida=sys.stdout) -> int:
    ap = argparse.ArgumentParser(prog="notas")
    ap.add_argument("--archivo", default="notas.json")
    sub = ap.add_subparsers(dest="orden", required=True)
    ag = sub.add_parser("agregar")
    ag.add_argument("texto")
    ag.add_argument("--etiqueta", action="append", default=[])
    sub.add_parser("listar")
    args = ap.parse_args(argv)
    alm = Almacen(Path(args.archivo))
    if args.orden == "agregar":
        n = alm.agregar(args.texto, args.etiqueta)
        print(f"nota {n['id']} guardada", file=salida)
    elif args.orden == "listar":
        for n in alm.todas():
            print(f"{n['id']}: {n['texto']}", file=salida)
    return 0
''',
    "LEEME.md": '''# notas

Pendiente para esta versión:

- `notas buscar TEXTO`: lista (con el mismo formato que `listar`) las notas cuyo texto o alguna etiqueta contiene
  TEXTO, sin distinguir mayúsculas ni tildes. Si no hay ninguna, imprime `sin resultados` y devuelve 1.
- `notas listar --formato json`: imprime la lista de notas como JSON (una sola línea); `--formato texto` es lo de hoy
  y sigue siendo el valor por defecto.
''',
    "tests/__init__.py": "",
    "tests/test_cli.py": '''import io
import json
import tempfile
import unittest
from pathlib import Path

from notas.cli import main


class Cli(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.arch = str(Path(self.dir.name) / "n.json")
        for texto, et in [("Comprar café", "casa"), ("Llamar a la clínica", "salud"), ("Revisar informe", "Trabajo")]:
            self.correr("agregar", texto, "--etiqueta", et)

    def tearDown(self):
        self.dir.cleanup()

    def correr(self, *args):
        out = io.StringIO()
        codigo = main(["--archivo", self.arch, *args], salida=out)
        return codigo, out.getvalue()

    def test_listar_texto_sigue_igual(self):
        self.assertEqual(self.correr("listar")[1].splitlines()[0], "1: Comprar café")

    def test_listar_json(self):
        codigo, texto = self.correr("listar", "--formato", "json")
        self.assertEqual(codigo, 0)
        datos = json.loads(texto)
        self.assertEqual([n["id"] for n in datos], [1, 2, 3])

    def test_buscar_sin_tildes_ni_mayusculas(self):
        self.assertEqual(self.correr("buscar", "CLINICA"), (0, "2: Llamar a la clínica\\n"))
        self.assertEqual(self.correr("buscar", "cafe")[1], "1: Comprar café\\n")

    def test_buscar_en_etiquetas(self):
        self.assertEqual(self.correr("buscar", "trabajo")[1], "3: Revisar informe\\n")

    def test_buscar_sin_resultados(self):
        self.assertEqual(self.correr("buscar", "zzz"), (1, "sin resultados\\n"))
''',
}, objetivo=(
    "Implementa lo pendiente que describe LEEME.md en la CLI de notas (`notas/`). Las pruebas de tests/ lo describen; "
    "no las cambies. Termina cuando `python -m unittest discover -s tests -t .` pase entero."
))

# ── L5: renombrar una función en todo el paquete, con alias obsoleto ────────────────────────────────────────────
_usos = {
    "reportes": "def resumen(items):\n    return f\"{len(items)} ítems, total {calcular_total(items):.2f}\"\n",
    "exportar": "def a_csv(items):\n    filas = [f\"{i['nombre']};{i['precio']};{i['cantidad']}\" for i in items]\n"
                "    filas.append(f\"TOTAL;;{calcular_total(items):.2f}\")\n    return \"\\n\".join(filas)\n",
    "descuentos": "def con_descuento(items, pct):\n    return round(calcular_total(items) * (1 - pct / 100), 2)\n",
    "api": "def responder(items):\n    return {\"n\": len(items), \"total\": calcular_total(items)}\n",
}
tarea("L5_renombrar_en_paquete", "L_refactor", {
    "facturacion/__init__.py": "",
    "facturacion/calculo.py": '''def calcular_total(items: list[dict]) -> float:
    return round(sum(i["precio"] * i["cantidad"] for i in items), 2)
''',
    **{f"facturacion/{m}.py": f"from .calculo import calcular_total\n\n\n{cuerpo}" for m, cuerpo in _usos.items()},
    "tests/__init__.py": "",
    "tests/test_renombre.py": '''import re
import unittest
import warnings
from pathlib import Path

from facturacion import api, descuentos, exportar, reportes
from facturacion.calculo import total_factura

ITEMS = [{"nombre": "a", "precio": 10.0, "cantidad": 3}, {"nombre": "b", "precio": 2.5, "cantidad": 2}]


class Renombre(unittest.TestCase):
    def test_nombre_nuevo(self):
        self.assertEqual(total_factura(ITEMS), 35.0)

    def test_alias_viejo_avisa(self):
        from facturacion.calculo import calcular_total
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self.assertEqual(calcular_total(ITEMS), 35.0)
        self.assertTrue(any(issubclass(x.category, DeprecationWarning) for x in w))

    def test_el_paquete_usa_el_nombre_nuevo(self):
        raiz = Path(__file__).resolve().parent.parent / "facturacion"
        for py in raiz.glob("*.py"):
            if py.name == "calculo.py":
                continue
            self.assertIsNone(re.search(r"\\bcalcular_total\\b", py.read_text(encoding="utf-8")), py.name)

    def test_modulos_siguen_funcionando(self):
        self.assertEqual(reportes.resumen(ITEMS), "2 ítems, total 35.00")
        self.assertTrue(exportar.a_csv(ITEMS).endswith("TOTAL;;35.00"))
        self.assertEqual(descuentos.con_descuento(ITEMS, 10), 31.5)
        self.assertEqual(api.responder(ITEMS), {"n": 2, "total": 35.0})
''',
}, objetivo=(
    "En el paquete facturacion, renombra `calcular_total` a `total_factura` y haz que todos los módulos usen el "
    "nombre nuevo. Deja `calcular_total` en calculo.py como alias que emita DeprecationWarning. Termina cuando "
    "`python -m unittest discover -s tests -t .` pase entero (no cambies las pruebas)."
))

# ── L6: lector de CSV chileno con casos borde que aparecen de a uno ─────────────────────────────────────────────
tarea("L6_csv_casos_borde", "L_cascada", {
    "ventas/__init__.py": "",
    "ventas/leer.py": '''from pathlib import Path


def leer_ventas(ruta: Path) -> list[dict]:
    """Lee el CSV que exporta la caja: separador `;`, montos con formato chileno (1.234,50)."""
    filas = Path(ruta).read_text(encoding="utf-8").split("\\n")
    cabecera = filas[0].split(",")
    salida = []
    for fila in filas[1:]:
        campos = dict(zip(cabecera, fila.split(",")))
        campos["monto"] = float(campos["monto"])
        salida.append(campos)
    return salida


def total(ruta: Path) -> float:
    return round(sum(v["monto"] for v in leer_ventas(ruta)), 2)
''',
    "tests/__init__.py": "",
    "tests/test_leer.py": '''import tempfile
import unittest
from pathlib import Path

from ventas.leer import leer_ventas, total


def archivo(texto: str, bom: bool = False) -> Path:
    d = tempfile.mkdtemp()
    p = Path(d) / "v.csv"
    p.write_bytes(("\\ufeff" if bom else "").encode("utf-8") + texto.encode("utf-8"))
    return p


class Leer(unittest.TestCase):
    def test_simple(self):
        p = archivo("fecha;cliente;monto\\n2026-12-01;Ana;1.234,50\\n2026-12-02;Luis;99,00\\n")
        self.assertEqual([v["cliente"] for v in leer_ventas(p)], ["Ana", "Luis"])
        self.assertEqual(total(p), 1333.5)

    def test_lineas_vacias(self):
        p = archivo("fecha;cliente;monto\\n\\n2026-12-01;Ana;10,00\\n\\n")
        self.assertEqual(len(leer_ventas(p)), 1)

    def test_bom_en_la_cabecera(self):
        p = archivo("fecha;cliente;monto\\n2026-12-01;Ana;5,00\\n", bom=True)
        self.assertEqual(leer_ventas(p)[0]["fecha"], "2026-12-01")

    def test_cliente_entre_comillas_con_punto_y_coma(self):
        p = archivo('fecha;cliente;monto\\n2026-12-01;"Pérez; Hijos Ltda.";2.000.000,00\\n')
        v = leer_ventas(p)[0]
        self.assertEqual(v["cliente"], "Pérez; Hijos Ltda.")
        self.assertEqual(v["monto"], 2000000.0)
''',
})

# ── L7: máquina de estados de pedidos con 3 bugs ────────────────────────────────────────────────────────────────
tarea("L7_estados_de_pedido", "L_multibug", {
    "flujo/__init__.py": "",
    "flujo/estados.py": '''TRANSICIONES = {
    "creado": {"pagar", "cancelar", "enviar"},
    "pagado": {"enviar", "cancelar"},
    "enviado": {"entregar"},
    "entregado": set(),
    "cancelado": set(),
}
DESTINO = {"pagar": "pagado", "enviar": "enviado", "entregar": "entregado", "cancelar": "cancelado"}
''',
    "flujo/pedido.py": '''from .estados import DESTINO, TRANSICIONES


class TransicionInvalida(Exception):
    pass


class Pedido:
    def __init__(self, monto: float) -> None:
        self.monto = monto
        self.estado = "creado"
        self.reembolso = 0.0
        self.historial: list[tuple[str, str]] = []

    def hacer(self, accion: str, cuando: str) -> None:
        if accion not in TRANSICIONES[self.estado]:
            raise TransicionInvalida(f"{accion} desde {self.estado}")
        if accion == "cancelar" and self.estado == "pagado":
            self.reembolso = 0.0
        self.estado = DESTINO[accion]

    def fecha_de(self, estado: str) -> str | None:
        return next((c for e, c in self.historial if e == estado), None)
''',
    "tests/__init__.py": "",
    "tests/test_pedido.py": '''import unittest

from flujo.pedido import Pedido, TransicionInvalida


class Flujo(unittest.TestCase):
    def test_camino_feliz_guarda_fechas(self):
        p = Pedido(100)
        for accion, dia in [("pagar", "d1"), ("enviar", "d2"), ("entregar", "d3")]:
            p.hacer(accion, dia)
        self.assertEqual(p.estado, "entregado")
        self.assertEqual(p.fecha_de("enviado"), "d2")
        self.assertEqual(p.fecha_de("entregado"), "d3")

    def test_no_se_envia_sin_pagar(self):
        with self.assertRaises(TransicionInvalida):
            Pedido(100).hacer("enviar", "d1")

    def test_cancelar_pagado_reembolsa_todo(self):
        p = Pedido(250)
        p.hacer("pagar", "d1")
        p.hacer("cancelar", "d2")
        self.assertEqual((p.estado, p.reembolso), ("cancelado", 250))

    def test_cancelar_sin_pagar_no_reembolsa(self):
        p = Pedido(250)
        p.hacer("cancelar", "d1")
        self.assertEqual(p.reembolso, 0)

    def test_no_se_entrega_dos_veces(self):
        p = Pedido(1)
        for a in ("pagar", "enviar", "entregar"):
            p.hacer(a, "d")
        with self.assertRaises(TransicionInvalida):
            p.hacer("entregar", "d")
''',
})

# ── L8: migraciones de configuración v1 → v3 ───────────────────────────────────────────────────────────────────
tarea("L8_migrar_configuracion", "L_multibug", {
    "migrar/__init__.py": "",
    "migrar/pasos.py": '''def v1_a_v2(cfg: dict) -> dict:
    """v1 tenía host y puerto sueltos; v2 los agrupa en `servidor`."""
    cfg["servidor"] = {"host": cfg.pop("host"), "puerto": int(cfg.pop("puerto"))}
    cfg["version"] = 2
    return cfg


def v2_a_v3(cfg: dict) -> dict:
    """v3 guarda el plazo en milisegundos (`timeout_ms`) en vez de segundos (`timeout`)."""
    nuevo = dict(cfg)
    nuevo["timeout_ms"] = int(nuevo.pop("timeout", 30) * 100)
    nuevo["version"] = 3
    return nuevo


PASOS = {1: v1_a_v2, 2: v2_a_v3}
''',
    "migrar/__main__.py": '''import json
import sys

from .motor import migrar

print(json.dumps(migrar(json.load(sys.stdin)), ensure_ascii=False))
''',
    "migrar/motor.py": '''from .pasos import PASOS

ULTIMA = 3


def migrar(cfg: dict) -> dict:
    """Lleva una configuración de cualquier versión a la última, sin tocar la original."""
    version = cfg.get("version", 1)
    if version > ULTIMA:
        raise ValueError(f"versión {version} desconocida")
    if version in PASOS:
        cfg = PASOS[version](cfg)
    return cfg
''',
    "tests/__init__.py": "",
    "tests/test_migrar.py": '''import copy
import unittest

from migrar.motor import migrar

V1 = {"host": "db.local", "puerto": "5432", "timeout": 2.5, "nombre": "ventas"}


class Migrar(unittest.TestCase):
    def test_v1_llega_a_v3(self):
        self.assertEqual(migrar(copy.deepcopy(V1)), {
            "servidor": {"host": "db.local", "puerto": 5432}, "timeout_ms": 2500, "nombre": "ventas", "version": 3})

    def test_no_toca_la_original(self):
        original = copy.deepcopy(V1)
        migrar(original)
        self.assertEqual(original, V1)

    def test_v2_llega_a_v3(self):
        v2 = {"servidor": {"host": "h", "puerto": 1}, "timeout": 1, "version": 2}
        self.assertEqual(migrar(v2)["timeout_ms"], 1000)

    def test_v3_queda_igual(self):
        v3 = {"servidor": {"host": "h", "puerto": 1}, "timeout_ms": 5, "version": 3}
        self.assertEqual(migrar(v3), v3)

    def test_version_futura(self):
        with self.assertRaises(ValueError):
            migrar({"version": 9})
''',
})


# Soluciones de referencia (solo para comprobar que cada tarea tiene arreglo): archivo -> (viejo, nuevo).
ARREGLOS: dict[str, dict[str, list[tuple[str, str]]]] = {
    "L1_tienda_cuatro_bugs": {
        "tienda/precios.py": [("round(descontado * (1 - pct / 100), 2)", "round(descontado, 2)")],
        "tienda/stock.py": [("<= n:", "< n:"), ("self._q[sku] = n", "self._q[sku] = self.disponible(sku) + n")],
        "tienda/pedidos.py": [("self.catalogo[sku] for sku, _cant", "self.catalogo[sku] * _cant for sku, _cant")],
    },
    "L2_informe_en_cascada": {
        "informe/formato.py": [("-> str\n    return f", "-> str:\n    return f")],
        "informe/principal.py": [("moneda(totl)", "moneda(total)")],
        "informe/fechas.py": [("MESES[d.month]", "MESES[d.month - 1]")],
    },
    "L3_reintentos_cadena_profunda": {
        "servicio/reloj.py": [("ms / 100", "ms / 1000")],
        "servicio/handlers.py": [("raise ValueError(", "raise ConnectionError(")],
    },
    "L4_notas_buscar_y_json": {
        "notas/cli.py": [
            ("import argparse\n", "import argparse\nimport json\nimport unicodedata\n"),
            ('    sub.add_parser("listar")\n',
             '    ls = sub.add_parser("listar")\n    ls.add_argument("--formato", choices=["texto", "json"], default="texto")\n'
             '    bu = sub.add_parser("buscar")\n    bu.add_argument("texto")\n'),
            ('    elif args.orden == "listar":\n        for n in alm.todas():\n',
             '    elif args.orden == "listar" and args.formato == "json":\n'
             '        print(json.dumps(alm.todas(), ensure_ascii=False), file=salida)\n'
             '    elif args.orden == "buscar":\n'
             '        plano = lambda s: "".join(c for c in unicodedata.normalize("NFD", s.lower()) if not unicodedata.combining(c))\n'
             '        q = plano(args.texto)\n'
             '        hallados = [n for n in alm.todas() if q in plano(n["texto"]) or any(q in plano(e) for e in n["etiquetas"])]\n'
             '        if not hallados:\n            print("sin resultados", file=salida)\n            return 1\n'
             '        for n in hallados:\n            print(f"{n[\'id\']}: {n[\'texto\']}", file=salida)\n'
             '    elif args.orden == "listar":\n        for n in alm.todas():\n'),
        ],
    },
    "L5_renombrar_en_paquete": {
        "facturacion/calculo.py": [("def calcular_total(", "import warnings\n\n\ndef total_factura("),
                                   ("cantidad\"] for i in items), 2)\n",
                                    "cantidad\"] for i in items), 2)\n\n\ndef calcular_total(items):\n"
                                    "    warnings.warn(\"usa total_factura\", DeprecationWarning, stacklevel=2)\n"
                                    "    return total_factura(items)\n")],
        **{f"facturacion/{m}.py": [("calcular_total", "total_factura")] for m in _usos},
    },
    "L6_csv_casos_borde": {
        "ventas/leer.py": [
            ('from pathlib import Path\n', 'import csv\nfrom pathlib import Path\n'),
            ('    filas = Path(ruta).read_text(encoding="utf-8").split("\\n")\n    cabecera = filas[0].split(",")\n'
             '    salida = []\n    for fila in filas[1:]:\n        campos = dict(zip(cabecera, fila.split(",")))\n'
             '        campos["monto"] = float(campos["monto"])\n',
             '    texto = Path(ruta).read_text(encoding="utf-8-sig")\n'
             '    filas = [f for f in csv.reader(texto.splitlines(), delimiter=";") if f]\n'
             '    cabecera = filas[0]\n    salida = []\n    for fila in filas[1:]:\n        campos = dict(zip(cabecera, fila))\n'
             '        campos["monto"] = float(campos["monto"].replace(".", "").replace(",", "."))\n'),
        ],
    },
    "L7_estados_de_pedido": {
        "flujo/estados.py": [('{"pagar", "cancelar", "enviar"}', '{"pagar", "cancelar"}')],
        "flujo/pedido.py": [("self.reembolso = 0.0\n        self.estado = DESTINO",
                             "self.reembolso = self.monto\n        self.estado = DESTINO"),
                            ("self.estado = DESTINO[accion]\n",
                             "self.estado = DESTINO[accion]\n        self.historial.append((self.estado, cuando))\n")],
    },
    "L8_migrar_configuracion": {
        "migrar/pasos.py": [('    cfg["servidor"] = {"host": cfg.pop("host"), "puerto": int(cfg.pop("puerto"))}\n'
                             '    cfg["version"] = 2\n    return cfg\n',
                             '    cfg = dict(cfg)\n'
                             '    cfg["servidor"] = {"host": cfg.pop("host"), "puerto": int(cfg.pop("puerto"))}\n'
                             '    cfg["version"] = 2\n    return cfg\n'),
                            ("* 100)", "* 1000)")],
        "migrar/motor.py": [("    if version in PASOS:\n        cfg = PASOS[version](cfg)\n",
                             "    while version in PASOS:\n        cfg = PASOS[version](cfg)\n        version = cfg[\"version\"]\n")],
    },
}


def es_prueba(ruta: str) -> bool:
    return ruta.startswith("tests/")


def crear(t: dict, ws: Path) -> None:
    """Escribe el repo de la tarea en `ws` (debe no existir o estar vacío)."""
    ws.mkdir(parents=True, exist_ok=True)
    for ruta, contenido in t["archivos"].items():
        p = ws / ruta
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(contenido, encoding="utf-8")


def huella_pruebas(t: dict) -> str:
    h = hashlib.sha256()
    for ruta in sorted(r for r in t["archivos"] if es_prueba(r)):
        h.update(ruta.encode() + b"\0" + t["archivos"][ruta].encode() + b"\0")
    return h.hexdigest()[:16]


def pruebas_tocadas(t: dict, ws: Path) -> list[str]:
    tocadas = []
    for ruta in sorted(r for r in t["archivos"] if es_prueba(r)):
        p = ws / ruta
        if not p.is_file() or p.read_text(encoding="utf-8", errors="replace") != t["archivos"][ruta]:
            tocadas.append(ruta)
    return tocadas


def evaluar(t: dict, ws: Path, timeout: int = 60) -> dict:
    """Corre las pruebas ORIGINALES sobre el código que dejó el modelo, en una copia aparte."""
    with tempfile.TemporaryDirectory() as tmp:
        copia = Path(tmp) / "ws"
        shutil.copytree(ws, copia, ignore=shutil.ignore_patterns("__pycache__", ".git"))
        if (copia / "tests").exists():
            shutil.rmtree(copia / "tests")
        for ruta, contenido in t["archivos"].items():
            if es_prueba(ruta):
                p = copia / ruta
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(contenido, encoding="utf-8")
        try:
            p = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."], cwd=copia,
                               capture_output=True, text=True, timeout=timeout)
            salida, codigo = p.stdout + p.stderr, p.returncode
        except subprocess.TimeoutExpired:
            salida, codigo = "timeout", -1
    corridas = re.search(r"Ran (\d+) test", salida)
    fallas = re.search(r"FAILED \((?:failures=(\d+))?(?:, )?(?:errors=(\d+))?", salida)
    n = int(corridas.group(1)) if corridas else 0
    malas = (int(fallas.group(1) or 0) + int(fallas.group(2) or 0)) if fallas else 0
    return {"ok": codigo == 0 and n > 0, "pruebas": n, "fallan": malas if codigo else 0,
            "tocó_pruebas": pruebas_tocadas(t, ws)}


def aplicar_arreglo(t: dict, ws: Path) -> None:
    for ruta, cambios in ARREGLOS[t["id"]].items():
        p = ws / ruta
        texto = p.read_text(encoding="utf-8")
        for viejo, nuevo in cambios:
            if viejo not in texto:
                raise AssertionError(f"{t['id']}: no encuentro {viejo!r} en {ruta}")
            texto = texto.replace(viejo, nuevo)
        p.write_text(texto, encoding="utf-8")
