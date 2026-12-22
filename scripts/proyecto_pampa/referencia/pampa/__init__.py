"""Intérprete de referencia de Pampa (solución oculta: nunca llega al modelo; solo la usa test_proyecto_continuo.py)."""
from __future__ import annotations

import math
import re
import sys
import threading

# ───────────────────────────── léxico

PALABRAS = {"var", "func", "retornar", "si", "sino", "mientras", "para", "romper", "continuar", "clase", "este",
            "super", "verdadero", "falso", "nulo", "imprimir", "y", "o", "intentar", "capturar", "lanzar"}
LETRAS_EXTRA = set("áéíóúüñÁÉÍÓÚÜÑ")
SIMPLES = set("(){}[],.;:+-*/%")
ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}


class Tok:
    __slots__ = ("tipo", "lex", "val", "linea")

    def __init__(self, tipo, lex, val, linea):
        self.tipo, self.lex, self.val, self.linea = tipo, lex, val, linea


def es_letra(c):
    return c.isascii() and (c.isalpha() or c == "_") or c in LETRAS_EXTRA


def lexico(src, errores):
    toks, i, linea, n = [], 0, 1, len(src)
    while i < n:
        c = src[i]
        if c == "\n":
            linea += 1
            i += 1
        elif c in " \t\r":
            i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
        elif c in SIMPLES:
            toks.append(Tok(c, c, None, linea))
            i += 1
        elif c in "!=<>":
            if i + 1 < n and src[i + 1] == "=":
                toks.append(Tok(c + "=", c + "=", None, linea))
                i += 2
            else:
                toks.append(Tok(c, c, None, linea))
                i += 1
        elif c == '"':
            inicio, i, partes, ok = linea, i + 1, [], False
            while i < n:
                d = src[i]
                if d == '"':
                    ok = True
                    i += 1
                    break
                if d == "\\" and i + 1 < n:
                    e = src[i + 1]
                    if e in ESCAPES:
                        partes.append(ESCAPES[e])
                    else:
                        errores.append((linea, f"escape inválido: '\\{e}'"))
                    if e == "\n":
                        linea += 1
                    i += 2
                    continue
                if d == "\n":
                    linea += 1
                partes.append(d)
                i += 1
            if not ok:
                errores.append((inicio, "cadena sin cerrar"))
                break
            toks.append(Tok("texto", "", "".join(partes), inicio))
        elif c.isdigit() and c.isascii():
            j = i
            while j < n and src[j].isascii() and src[j].isdigit():
                j += 1
            if j + 1 < n and src[j] == "." and src[j + 1].isascii() and src[j + 1].isdigit():
                j += 1
                while j < n and src[j].isascii() and src[j].isdigit():
                    j += 1
            toks.append(Tok("número", src[i:j], float(src[i:j]), linea))
            i = j
        elif es_letra(c):
            j = i
            while j < n and (es_letra(src[j]) or (src[j].isascii() and src[j].isdigit())):
                j += 1
            pal = src[i:j]
            toks.append(Tok(pal if pal in PALABRAS else "id", pal, None, linea))
            i = j
        else:
            errores.append((linea, f"carácter inesperado: '{c}'"))
            i += 1
    toks.append(Tok("fin", "", None, linea))
    return toks


# ───────────────────────────── árbol

class N:
    __slots__ = ("k", "a", "linea")

    def __init__(self, k, linea, *a):
        self.k, self.linea, self.a = k, linea, a


class ErrorSintaxis(Exception):
    pass


class Analizador:
    def __init__(self, toks, errores):
        self.t, self.p, self.err = toks, 0, errores

    def ver(self, *tipos):
        return self.t[self.p].tipo in tipos

    def tomar(self, *tipos):
        if self.t[self.p].tipo in tipos:
            self.p += 1
            return self.t[self.p - 1]
        return None

    def exigir(self, tipo, msg):
        if self.ver(tipo):
            return self.tomar(tipo)
        self.fallar(msg)

    def fallar(self, msg, tok=None):
        tok = tok or self.t[self.p]
        donde = "al final" if tok.tipo == "fin" else f"en '{tok.lex}'"
        self.err.append((tok.linea, f"{donde}: {msg}", "sintaxis"))
        raise ErrorSintaxis

    def sincronizar(self):
        if self.ver("fin"):
            return
        self.p += 1
        while not self.ver("fin"):
            if self.t[self.p - 1].tipo == ";":
                return
            if self.ver("clase", "func", "var", "para", "si", "mientras", "imprimir", "retornar", "intentar", "lanzar"):
                return
            self.p += 1

    def programa(self):
        sents = []
        while not self.ver("fin"):
            s = self.declaracion()
            if s is not None:
                sents.append(s)
        return sents

    def declaracion(self):
        try:
            if self.ver("clase"):
                return self.clase()
            if self.ver("func") and self.t[self.p + 1].tipo == "id":
                self.tomar("func")
                return self.funcion("func")
            if self.tomar("var"):
                return self.var()
            return self.sentencia()
        except ErrorSintaxis:
            self.sincronizar()
            return None

    def clase(self):
        lin = self.tomar("clase").linea
        nombre = self.exigir("id", "se esperaba el nombre de la clase")
        sup = None
        if self.tomar("<"):
            s = self.exigir("id", "se esperaba el nombre de la superclase")
            sup = N("var", s.linea, s.lex)
        self.exigir("{", "se esperaba '{'")
        metodos = []
        while not self.ver("}", "fin"):
            metodos.append(self.funcion("metodo"))
        self.exigir("}", "se esperaba '}'")
        return N("clase", lin, nombre.lex, sup, metodos)

    def funcion(self, tipo):
        nombre = self.exigir("id", "se esperaba un nombre")
        params, cuerpo = self.firma()
        return N("func", nombre.linea, nombre.lex, params, cuerpo, tipo)

    def firma(self):
        self.exigir("(", "se esperaba '('")
        params = []
        if not self.ver(")"):
            while True:
                params.append(self.exigir("id", "se esperaba un parámetro").lex)
                if not self.tomar(","):
                    break
        self.exigir(")", "se esperaba ')'")
        self.exigir("{", "se esperaba '{'")
        return params, self.bloque()

    def var(self):
        nombre = self.exigir("id", "se esperaba el nombre de la variable")
        ini = self.expresion() if self.tomar("=") else None
        self.exigir(";", "se esperaba ';'")
        return N("decl", nombre.linea, nombre.lex, ini)

    def sentencia(self):
        t = self.t[self.p]
        if self.tomar("imprimir"):
            e = self.expresion()
            self.exigir(";", "se esperaba ';'")
            return N("imprimir", t.linea, e)
        if self.tomar("{"):
            return N("bloque", t.linea, self.bloque())
        if self.tomar("si"):
            self.exigir("(", "se esperaba '('")
            c = self.expresion()
            self.exigir(")", "se esperaba ')'")
            entonces = self.sentencia()
            sino = self.sentencia() if self.tomar("sino") else None
            return N("si", t.linea, c, entonces, sino)
        if self.tomar("mientras"):
            self.exigir("(", "se esperaba '('")
            c = self.expresion()
            self.exigir(")", "se esperaba ')'")
            return N("mientras", t.linea, c, self.sentencia(), None)
        if self.tomar("para"):
            self.exigir("(", "se esperaba '('")
            if self.tomar(";"):
                ini = None
            elif self.tomar("var"):
                ini = self.var()
            else:
                e = self.expresion()
                self.exigir(";", "se esperaba ';'")
                ini = N("expr", t.linea, e)
            c = None if self.ver(";") else self.expresion()
            self.exigir(";", "se esperaba ';'")
            inc = None if self.ver(")") else self.expresion()
            self.exigir(")", "se esperaba ')'")
            cuerpo = self.sentencia()
            ciclo = N("mientras", t.linea, c or N("lit", t.linea, True), cuerpo, inc)
            return N("bloque", t.linea, [ini, ciclo]) if ini else ciclo
        if self.tomar("romper"):
            self.exigir(";", "se esperaba ';'")
            return N("romper", t.linea)
        if self.tomar("continuar"):
            self.exigir(";", "se esperaba ';'")
            return N("continuar", t.linea)
        if self.tomar("retornar"):
            e = None if self.ver(";") else self.expresion()
            self.exigir(";", "se esperaba ';'")
            return N("retornar", t.linea, e)
        if self.tomar("lanzar"):
            e = self.expresion()
            self.exigir(";", "se esperaba ';'")
            return N("lanzar", t.linea, e)
        if self.tomar("intentar"):
            self.exigir("{", "se esperaba '{'")
            cuerpo = self.bloque()
            self.exigir("capturar", "se esperaba 'capturar'")
            self.exigir("(", "se esperaba '('")
            nombre = self.exigir("id", "se esperaba un nombre")
            self.exigir(")", "se esperaba ')'")
            self.exigir("{", "se esperaba '{'")
            return N("intentar", t.linea, cuerpo, nombre.lex, self.bloque())
        e = self.expresion()
        self.exigir(";", "se esperaba ';'")
        return N("expr", t.linea, e)

    def bloque(self):
        sents = []
        while not self.ver("}", "fin"):
            s = self.declaracion()
            if s is not None:
                sents.append(s)
        self.exigir("}", "se esperaba '}'")
        return sents

    def expresion(self):
        return self.asignacion()

    def asignacion(self):
        izq = self.o()
        if self.ver("="):
            igual = self.tomar("=")
            der = self.asignacion()
            if izq.k == "var":
                return N("asig", igual.linea, izq.a[0], der)
            if izq.k == "prop":
                return N("asigprop", igual.linea, izq.a[0], izq.a[1], der)
            if izq.k == "indice":
                return N("asigindice", igual.linea, izq.a[0], izq.a[1], der)
            self.err.append((igual.linea, "en '=': destino de asignación inválido", "sintaxis"))
        return izq

    def o(self):
        e = self.y()
        while self.ver("o"):
            t = self.tomar("o")
            e = N("logico", t.linea, "o", e, self.y())
        return e

    def y(self):
        e = self.igualdad()
        while self.ver("y"):
            t = self.tomar("y")
            e = N("logico", t.linea, "y", e, self.igualdad())
        return e

    def binario(self, siguiente, ops):
        e = siguiente()
        while self.ver(*ops):
            t = self.tomar(*ops)
            e = N("bin", t.linea, t.tipo, e, siguiente())
        return e

    def igualdad(self):
        return self.binario(self.comparacion, ("==", "!="))

    def comparacion(self):
        return self.binario(self.termino, ("<", "<=", ">", ">="))

    def termino(self):
        return self.binario(self.factor, ("+", "-"))

    def factor(self):
        return self.binario(self.unario, ("*", "/", "%"))

    def unario(self):
        if self.ver("!", "-"):
            t = self.tomar("!", "-")
            return N("un", t.linea, t.tipo, self.unario())
        return self.llamada()

    def llamada(self):
        e = self.primario()
        while True:
            if self.ver("("):
                t = self.tomar("(")
                args = []
                if not self.ver(")"):
                    while True:
                        args.append(self.expresion())
                        if not self.tomar(","):
                            break
                self.exigir(")", "se esperaba ')'")
                e = N("llamada", t.linea, e, args)
            elif self.ver("."):
                self.tomar(".")
                nombre = self.exigir("id", "se esperaba un nombre de propiedad")
                e = N("prop", nombre.linea, e, nombre.lex)
            elif self.ver("["):
                t = self.tomar("[")
                i = self.expresion()
                self.exigir("]", "se esperaba ']'")
                e = N("indice", t.linea, e, i)
            else:
                return e

    def primario(self):
        t = self.t[self.p]
        if self.tomar("número", "texto"):
            return N("lit", t.linea, t.val)
        if self.tomar("verdadero"):
            return N("lit", t.linea, True)
        if self.tomar("falso"):
            return N("lit", t.linea, False)
        if self.tomar("nulo"):
            return N("lit", t.linea, None)
        if self.tomar("este"):
            return N("este", t.linea)
        if self.tomar("super"):
            self.exigir(".", "se esperaba '.' después de 'super'")
            m = self.exigir("id", "se esperaba un método")
            return N("super", t.linea, m.lex)
        if self.tomar("id"):
            return N("var", t.linea, t.lex)
        if self.tomar("("):
            e = self.expresion()
            self.exigir(")", "se esperaba ')'")
            return e
        if self.tomar("["):
            elems = []
            if not self.ver("]"):
                while True:
                    elems.append(self.expresion())
                    if not self.tomar(","):
                        break
            self.exigir("]", "se esperaba ']'")
            return N("lista", t.linea, elems)
        if self.tomar("{"):
            pares = []
            if not self.ver("}"):
                while True:
                    k = self.expresion()
                    self.exigir(":", "se esperaba ':'")
                    pares.append((k, self.expresion()))
                    if not self.tomar(","):
                        break
            self.exigir("}", "se esperaba '}'")
            return N("dicc", t.linea, pares)
        if self.tomar("func"):
            params, cuerpo = self.firma()
            return N("lambda", t.linea, params, cuerpo)
        self.fallar("se esperaba una expresión")


# ───────────────────────────── resolución

class Resolutor:
    def __init__(self, errores):
        self.err = errores
        self.alcances: list[dict] = []
        self.prof: dict[int, int] = {}
        self.funcion = None
        self.clase = None
        self.ciclos = 0

    def error(self, linea, msg):
        self.err.append((linea, msg))

    def declarar(self, nombre, linea):
        if not self.alcances:
            return
        a = self.alcances[-1]
        if nombre in a:
            self.error(linea, f"ya existe una variable '{nombre}' en este alcance")
        a[nombre] = False

    def definir(self, nombre):
        if self.alcances:
            self.alcances[-1][nombre] = True

    def local(self, nodo, nombre):
        for i in range(len(self.alcances) - 1, -1, -1):
            if nombre in self.alcances[i]:
                self.prof[id(nodo)] = len(self.alcances) - 1 - i
                return

    def sents(self, ss):
        for s in ss:
            self.s(s)

    def s(self, n):
        k = n.k
        if k == "bloque":
            self.alcances.append({})
            self.sents(n.a[0])
            self.alcances.pop()
        elif k == "decl":
            self.declarar(n.a[0], n.linea)
            if n.a[1] is not None:
                self.e(n.a[1])
            self.definir(n.a[0])
        elif k == "func":
            self.declarar(n.a[0], n.linea)
            self.definir(n.a[0])
            self.fn(n.a[1], n.a[2], "func", n.linea)
        elif k == "clase":
            nombre, sup, metodos = n.a
            previa = self.clase
            self.clase = "clase"
            self.declarar(nombre, n.linea)
            self.definir(nombre)
            if sup is not None:
                if sup.a[0] == nombre:
                    self.error(sup.linea, "una clase no puede heredar de sí misma")
                self.clase = "subclase"
                self.e(sup)
                self.alcances.append({"super": True})
            self.alcances.append({"este": True})
            for m in metodos:
                self.fn(m.a[1], m.a[2], "iniciar" if m.a[0] == "iniciar" else "metodo", m.linea)
            self.alcances.pop()
            if sup is not None:
                self.alcances.pop()
            self.clase = previa
        elif k in ("expr", "imprimir", "lanzar"):
            self.e(n.a[0])
        elif k == "si":
            self.e(n.a[0])
            self.s(n.a[1])
            if n.a[2] is not None:
                self.s(n.a[2])
        elif k == "mientras":
            self.e(n.a[0])
            self.ciclos += 1
            self.s(n.a[1])
            self.ciclos -= 1
            if n.a[2] is not None:
                self.e(n.a[2])
        elif k in ("romper", "continuar"):
            if not self.ciclos:
                self.error(n.linea, f"'{k}' fuera de un ciclo")
        elif k == "retornar":
            if self.funcion is None:
                self.error(n.linea, "'retornar' fuera de una función")
            elif n.a[0] is not None and self.funcion == "iniciar":
                self.error(n.linea, "no se puede retornar un valor desde 'iniciar'")
            if n.a[0] is not None:
                self.e(n.a[0])
        elif k == "intentar":
            cuerpo, nombre, manejo = n.a
            self.alcances.append({})
            self.sents(cuerpo)
            self.alcances.pop()
            self.alcances.append({nombre: True})
            self.sents(manejo)
            self.alcances.pop()

    def fn(self, params, cuerpo, tipo, linea):
        previa, ciclos = self.funcion, self.ciclos
        self.funcion, self.ciclos = tipo, 0
        self.alcances.append({})
        for p in params:
            self.declarar(p, linea)
            self.definir(p)
        self.sents(cuerpo)
        self.alcances.pop()
        self.funcion, self.ciclos = previa, ciclos

    def e(self, n):
        k = n.k
        if k == "var":
            if self.alcances and self.alcances[-1].get(n.a[0]) is False:
                self.error(n.linea, f"no se puede leer '{n.a[0]}' en su propio inicializador")
            self.local(n, n.a[0])
        elif k == "asig":
            self.e(n.a[1])
            self.local(n, n.a[0])
        elif k in ("bin", "logico"):
            self.e(n.a[1])
            self.e(n.a[2])
        elif k == "un":
            self.e(n.a[1])
        elif k == "llamada":
            self.e(n.a[0])
            for x in n.a[1]:
                self.e(x)
        elif k == "prop":
            self.e(n.a[0])
        elif k == "asigprop":
            self.e(n.a[2])
            self.e(n.a[0])
        elif k == "indice":
            self.e(n.a[0])
            self.e(n.a[1])
        elif k == "asigindice":
            self.e(n.a[0])
            self.e(n.a[1])
            self.e(n.a[2])
        elif k == "lista":
            for x in n.a[0]:
                self.e(x)
        elif k == "dicc":
            for a, b in n.a[0]:
                self.e(a)
                self.e(b)
        elif k == "lambda":
            self.fn(n.a[0], n.a[1], "func", n.linea)
        elif k == "este":
            if self.clase is None:
                self.error(n.linea, "no se puede usar 'este' fuera de una clase")
            else:
                self.local(n, "este")
        elif k == "super":
            if self.clase is None:
                self.error(n.linea, "no se puede usar 'super' fuera de una clase")
            elif self.clase != "subclase":
                self.error(n.linea, "no se puede usar 'super' en una clase sin superclase")
            else:
                self.local(n, "super")


# ───────────────────────────── ejecución

class ErrorEjecucion(Exception):
    def __init__(self, linea, msg):
        super().__init__(msg)
        self.linea, self.msg = linea, msg


class Lanzado(Exception):
    def __init__(self, valor, linea):
        super().__init__()
        self.valor, self.linea = valor, linea


class Retorno(Exception):
    def __init__(self, valor):
        super().__init__()
        self.valor = valor


class Romper(Exception):
    pass


class Continuar(Exception):
    pass


class Entorno:
    __slots__ = ("v", "padre")

    def __init__(self, padre=None):
        self.v, self.padre = {}, padre

    def ancestro(self, d):
        e = self
        for _ in range(d):
            e = e.padre
        return e


class Funcion:
    def __init__(self, nombre, params, cuerpo, cierre, es_iniciar=False):
        self.nombre, self.params, self.cuerpo, self.cierre, self.es_iniciar = nombre, params, cuerpo, cierre, es_iniciar

    def aridad(self):
        return len(self.params)

    def ligar(self, inst):
        e = Entorno(self.cierre)
        e.v["este"] = inst
        return Funcion(self.nombre, self.params, self.cuerpo, e, self.es_iniciar)


class Nativa:
    def __init__(self, aridad, fn):
        self._aridad, self.fn = aridad, fn

    def aridad(self):
        return self._aridad


class Clase:
    def __init__(self, nombre, sup, metodos):
        self.nombre, self.sup, self.metodos = nombre, sup, metodos

    def buscar(self, n):
        c = self
        while c is not None:
            if n in c.metodos:
                return c.metodos[n]
            c = c.sup
        return None

    def aridad(self):
        ini = self.buscar("iniciar")
        return ini.aridad() if ini else 0


class Instancia:
    def __init__(self, clase):
        self.clase, self.campos = clase, {}


MAX_PROF = 5000


def num_texto(x):
    if x == int(x) and abs(x) < 1e16:
        return str(int(x)) if x != 0 or math.copysign(1, x) > 0 else "-0"
    return repr(x)


def texto(v, dentro=False):
    if v is None:
        return "nulo"
    if v is True:
        return "verdadero"
    if v is False:
        return "falso"
    if isinstance(v, float):
        return num_texto(v) if math.isfinite(v) else ("inf" if v > 0 else "-inf") if not math.isnan(v) else "nan"
    if isinstance(v, str):
        return '"' + v + '"' if dentro else v
    if isinstance(v, list):
        return "[" + ", ".join(texto(x, True) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{texto(k, True)}: {texto(x, True)}" for k, x in v.items()) + "}"
    if isinstance(v, Funcion):
        return f"<func {v.nombre}>" if v.nombre else "<func anónima>"
    if isinstance(v, Nativa):
        return "<func nativa>"
    if isinstance(v, Clase):
        return f"<clase {v.nombre}>"
    if isinstance(v, Instancia):
        return f"<instancia de {v.clase.nombre}>"
    return str(v)


def tipo_de(v):
    if v is None:
        return "nulo"
    if isinstance(v, bool):
        return "lógico"
    if isinstance(v, float):
        return "número"
    if isinstance(v, str):
        return "texto"
    if isinstance(v, list):
        return "lista"
    if isinstance(v, dict):
        return "diccionario"
    if isinstance(v, (Funcion, Nativa)):
        return "función"
    if isinstance(v, Clase):
        return "clase"
    return "instancia"


def verdad(v):
    return not (v is None or v is False)


def igual(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (float, str)) or isinstance(b, (float, str)):
        return type(a) is type(b) and a == b
    return a is b


def es_num(x):
    return isinstance(x, float)


class Interprete:
    def __init__(self, prof, salida):
        self.prof, self.salida = prof, salida
        self.globales = Entorno()
        self.prof_llamadas = 0
        g = self.globales.v

        def largo(x):
            if isinstance(x, (str, list, dict)):
                return float(len(x))
            raise ErrorEjecucion(self.linea_actual, "largo no acepta este valor")

        def numero(t):
            try:
                if not isinstance(t, str):
                    raise ValueError
                s = t.strip()
                if not re.fullmatch(r"-?[0-9]+(\.[0-9]+)?", s):
                    raise ValueError
                return float(s)
            except ValueError:
                raise ErrorEjecucion(self.linea_actual, f"no es un número: '{texto(t)}'") from None

        def claves(d):
            if not isinstance(d, dict):
                raise ErrorEjecucion(self.linea_actual, "claves no acepta este valor")
            return list(d.keys())

        g["largo"] = Nativa(1, largo)
        g["texto"] = Nativa(1, lambda x: texto(x))
        g["numero"] = Nativa(1, numero)
        g["tipo"] = Nativa(1, tipo_de)
        g["claves"] = Nativa(1, claves)
        self.linea_actual = 0

    # sentencias
    def bloque(self, sents, entorno):
        for s in sents:
            self.s(s, entorno)

    def s(self, n, ent):
        k = n.k
        if k == "expr":
            self.e(n.a[0], ent)
        elif k == "imprimir":
            self.salida.write(texto(self.e(n.a[0], ent)) + "\n")
        elif k == "decl":
            ent.v[n.a[0]] = self.e(n.a[1], ent) if n.a[1] is not None else None
        elif k == "bloque":
            self.bloque(n.a[0], Entorno(ent))
        elif k == "si":
            if verdad(self.e(n.a[0], ent)):
                self.s(n.a[1], ent)
            elif n.a[2] is not None:
                self.s(n.a[2], ent)
        elif k == "mientras":
            cond, cuerpo, inc = n.a
            while verdad(self.e(cond, ent)):
                try:
                    self.s(cuerpo, ent)
                except Romper:
                    break
                except Continuar:
                    pass
                if inc is not None:
                    self.e(inc, ent)
        elif k == "func":
            ent.v[n.a[0]] = Funcion(n.a[0], n.a[1], n.a[2], ent)
        elif k == "retornar":
            raise Retorno(self.e(n.a[0], ent) if n.a[0] is not None else None)
        elif k == "romper":
            raise Romper
        elif k == "continuar":
            raise Continuar
        elif k == "lanzar":
            raise Lanzado(self.e(n.a[0], ent), n.linea)
        elif k == "intentar":
            cuerpo, nombre, manejo = n.a
            try:
                self.bloque(cuerpo, Entorno(ent))
            except Lanzado as ex:
                self.capturar(manejo, nombre, ex.valor, ent)
            except ErrorEjecucion as ex:
                self.capturar(manejo, nombre, ex.msg, ent)
        elif k == "clase":
            nombre, supn, metodos = n.a
            sup = None
            if supn is not None:
                sup = self.e(supn, ent)
                if not isinstance(sup, Clase):
                    raise ErrorEjecucion(supn.linea, "solo se puede heredar de una clase")
            ent.v[nombre] = None
            ce = ent
            if sup is not None:
                ce = Entorno(ent)
                ce.v["super"] = sup
            ms = {m.a[0]: Funcion(m.a[0], m.a[1], m.a[2], ce, m.a[0] == "iniciar") for m in metodos}
            ent.v[nombre] = Clase(nombre, sup, ms)

    def capturar(self, manejo, nombre, valor, ent):
        e = Entorno(ent)
        e.v[nombre] = valor
        self.bloque(manejo, e)

    # expresiones
    def buscar(self, n, nombre, ent):
        d = self.prof.get(id(n))
        if d is not None:
            return ent.ancestro(d).v[nombre]
        if nombre in self.globales.v:
            return self.globales.v[nombre]
        raise ErrorEjecucion(n.linea, f"variable '{nombre}' no definida")

    def e(self, n, ent):
        k = n.k
        if k == "lit":
            return n.a[0]
        if k == "var":
            return self.buscar(n, n.a[0], ent)
        if k == "asig":
            v = self.e(n.a[1], ent)
            d = self.prof.get(id(n))
            if d is not None:
                ent.ancestro(d).v[n.a[0]] = v
            elif n.a[0] in self.globales.v:
                self.globales.v[n.a[0]] = v
            else:
                raise ErrorEjecucion(n.linea, f"variable '{n.a[0]}' no definida")
            return v
        if k == "logico":
            izq = self.e(n.a[1], ent)
            if n.a[0] == "o":
                return izq if verdad(izq) else self.e(n.a[2], ent)
            return self.e(n.a[2], ent) if verdad(izq) else izq
        if k == "un":
            v = self.e(n.a[1], ent)
            if n.a[0] == "!":
                return not verdad(v)
            if not es_num(v):
                raise ErrorEjecucion(n.linea, "el operando debe ser un número")
            return -v
        if k == "bin":
            return self.binario(n, self.e(n.a[1], ent), self.e(n.a[2], ent))
        if k == "llamada":
            f = self.e(n.a[0], ent)
            args = [self.e(x, ent) for x in n.a[1]]
            return self.llamar(f, args, n.linea)
        if k == "prop":
            return self.propiedad(self.e(n.a[0], ent), n.a[1], n.linea)
        if k == "asigprop":
            obj = self.e(n.a[0], ent)
            if not isinstance(obj, Instancia):
                raise ErrorEjecucion(n.linea, "solo las instancias tienen propiedades")
            v = self.e(n.a[2], ent)
            obj.campos[n.a[1]] = v
            return v
        if k == "indice":
            return self.indexar(self.e(n.a[0], ent), self.e(n.a[1], ent), n.linea)
        if k == "asigindice":
            obj, i = self.e(n.a[0], ent), self.e(n.a[1], ent)
            v = self.e(n.a[2], ent)
            if isinstance(obj, list):
                obj[self.pos(obj, i, n.linea)] = v
            elif isinstance(obj, dict):
                obj[self.clave(i, n.linea)] = v
            elif isinstance(obj, str):
                raise ErrorEjecucion(n.linea, "los textos no se pueden modificar")
            else:
                raise ErrorEjecucion(n.linea, "solo se pueden indexar listas, diccionarios y textos")
            return v
        if k == "lista":
            return [self.e(x, ent) for x in n.a[0]]
        if k == "dicc":
            d = {}
            for a, b in n.a[0]:
                d[self.clave(self.e(a, ent), n.linea)] = self.e(b, ent)
            return d
        if k == "lambda":
            return Funcion(None, n.a[0], n.a[1], ent)
        if k == "este":
            return self.buscar(n, "este", ent)
        if k == "super":
            d = self.prof[id(n)]
            sup = ent.ancestro(d).v["super"]
            inst = ent.ancestro(d - 1).v["este"]
            m = sup.buscar(n.a[0])
            if m is None:
                raise ErrorEjecucion(n.linea, f"propiedad '{n.a[0]}' no definida")
            return m.ligar(inst)
        raise AssertionError(k)

    def binario(self, n, a, b):
        op = n.a[0]
        if op == "+":
            if es_num(a) and es_num(b):
                return a + b
            if isinstance(a, str) and isinstance(b, str):
                return a + b
            raise ErrorEjecucion(n.linea, "los operandos de + deben ser dos números o dos textos")
        if op in ("-", "*", "/", "%"):
            if not (es_num(a) and es_num(b)):
                raise ErrorEjecucion(n.linea, "los operandos deben ser números")
            if op == "-":
                return a - b
            if op == "*":
                return a * b
            if b == 0:
                raise ErrorEjecucion(n.linea, "división por cero")
            return a / b if op == "/" else math.fmod(a, b)
        if op in ("<", "<=", ">", ">="):
            if not ((es_num(a) and es_num(b)) or (isinstance(a, str) and isinstance(b, str))):
                raise ErrorEjecucion(n.linea, "no se pueden comparar estos valores")
            return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[op]
        if op == "==":
            return igual(a, b)
        return not igual(a, b)

    def aridad(self, esperada, llegaron, linea):
        if esperada != llegaron:
            s = "se esperaba 1 argumento" if esperada == 1 else f"se esperaban {esperada} argumentos"
            raise ErrorEjecucion(linea, f"{s} y llegaron {llegaron}")

    def llamar(self, f, args, linea):
        if isinstance(f, Nativa):
            self.aridad(f.aridad(), len(args), linea)
            self.linea_actual = linea
            return f.fn(*args)
        if isinstance(f, Clase):
            inst = Instancia(f)
            ini = f.buscar("iniciar")
            if ini is not None:
                self.llamar(ini.ligar(inst), args, linea)
            else:
                self.aridad(0, len(args), linea)
            return inst
        if not isinstance(f, Funcion):
            raise ErrorEjecucion(linea, "solo se pueden llamar funciones y clases")
        self.aridad(f.aridad(), len(args), linea)
        if self.prof_llamadas >= MAX_PROF:
            raise ErrorEjecucion(linea, "desbordamiento de pila")
        ent = Entorno(f.cierre)
        for p, a in zip(f.params, args):
            ent.v[p] = a
        self.prof_llamadas += 1
        try:
            self.bloque(f.cuerpo, ent)
            res = None
        except Retorno as r:
            res = r.valor
        finally:
            self.prof_llamadas -= 1
        if f.es_iniciar:
            return f.cierre.v["este"]
        return res

    def propiedad(self, obj, nombre, linea):
        if isinstance(obj, Instancia):
            if nombre in obj.campos:
                return obj.campos[nombre]
            m = obj.clase.buscar(nombre)
            if m is not None:
                return m.ligar(obj)
            raise ErrorEjecucion(linea, f"propiedad '{nombre}' no definida")
        metodos = None
        if isinstance(obj, list):
            metodos = self.metodos_lista(obj, linea)
        elif isinstance(obj, str):
            metodos = self.metodos_texto(obj, linea)
        elif isinstance(obj, dict):
            metodos = self.metodos_dicc(obj, linea)
        if metodos is None:
            raise ErrorEjecucion(linea, "solo las instancias tienen propiedades")
        if nombre not in metodos:
            raise ErrorEjecucion(linea, f"propiedad '{nombre}' no definida")
        ar, fn = metodos[nombre]
        return Nativa(ar, fn)

    def metodos_lista(self, l, linea):
        def sacar():
            if not l:
                raise ErrorEjecucion(self.linea_actual, "la lista está vacía")
            return l.pop()
        return {"agregar": (1, lambda x: l.append(x)), "sacar": (0, sacar),
                "contiene": (1, lambda x: any(igual(x, y) for y in l))}

    def metodos_texto(self, t, linea):
        def partir(sep):
            if not isinstance(sep, str):
                raise ErrorEjecucion(self.linea_actual, "se esperaba un texto")
            if sep == "":
                raise ErrorEjecucion(self.linea_actual, "separador vacío")
            return t.split(sep)

        def txt(x):
            if not isinstance(x, str):
                raise ErrorEjecucion(self.linea_actual, "se esperaba un texto")
            return x
        return {"mayusculas": (0, lambda: t.upper()), "minusculas": (0, lambda: t.lower()), "partir": (1, partir),
                "contiene": (1, lambda s: txt(s) in t),
                "reemplazar": (2, lambda a, b: t.replace(txt(a), txt(b)) if a != "" else t)}

    def metodos_dicc(self, d, linea):
        def quitar(k):
            k = self.clave(k, self.linea_actual)
            if k not in d:
                raise ErrorEjecucion(self.linea_actual, f"clave no encontrada: {texto(k, True)}")
            return d.pop(k)
        return {"tiene": (1, lambda k: self.clave(k, self.linea_actual) in d), "quitar": (1, quitar)}

    def pos(self, seq, i, linea):
        if not es_num(i) or i != int(i):
            raise ErrorEjecucion(linea, "el índice debe ser un entero")
        i = int(i)
        if i < 0:
            i += len(seq)
        if not 0 <= i < len(seq):
            raise ErrorEjecucion(linea, "índice fuera de rango")
        return i

    def clave(self, k, linea):
        if isinstance(k, bool) or not isinstance(k, (float, str)):
            raise ErrorEjecucion(linea, "clave inválida")
        return k

    def indexar(self, obj, i, linea):
        if isinstance(obj, (list, str)):
            return obj[self.pos(obj, i, linea)]
        if isinstance(obj, dict):
            k = self.clave(i, linea)
            if k not in obj:
                raise ErrorEjecucion(linea, f"clave no encontrada: {texto(k, True)}")
            return obj[k]
        raise ErrorEjecucion(linea, "solo se pueden indexar listas, diccionarios y textos")


def correr(src, salida=sys.stdout, errores=sys.stderr) -> int:
    err = []
    toks = lexico(src, err)
    sents = Analizador(toks, err).programa()
    if err:
        for e in sorted(err, key=lambda x: x[0]):
            errores.write(f"[línea {e[0]}] Error {e[1]}\n" if len(e) == 3 else f"[línea {e[0]}] Error: {e[1]}\n")
        return 65
    err2 = []
    r = Resolutor(err2)
    r.sents(sents)
    if err2:
        for linea, msg in sorted(err2, key=lambda x: x[0]):
            errores.write(f"[línea {linea}] Error: {msg}\n")
        return 65
    it = Interprete(r.prof, salida)
    try:
        it.bloque(sents, it.globales)
    except ErrorEjecucion as ex:
        salida.flush()
        errores.write(f"[línea {ex.linea}] Error: {ex.msg}\n")
        return 70
    except Lanzado as ex:
        salida.flush()
        errores.write(f"[línea {ex.linea}] Error: excepción no capturada: {texto(ex.valor)}\n")
        return 70
    return 0


def principal(argv) -> int:
    if len(argv) != 1:
        sys.stderr.write("Uso: python3 -m pampa archivo.pampa\n")
        return 64
    try:
        with open(argv[0], encoding="utf-8") as f:
            src = f.read()
    except OSError:
        sys.stderr.write(f"Error: no se pudo abrir '{argv[0]}'\n")
        return 66
    resultado = [1]

    def hilo():
        resultado[0] = correr(src)

    sys.setrecursionlimit(1_000_000)
    threading.stack_size(512 * 1024 * 1024)
    t = threading.Thread(target=hilo)
    t.start()
    t.join()
    sys.stdout.flush()
    return resultado[0]
