# Pampa

Escribe en Python 3 (solo biblioteca estándar) un intérprete del lenguaje Pampa, que se describe abajo. Se corre así, desde
la raíz de este directorio:

    python3 -m pampa archivo.pampa

Las pruebas están en `tests/`: `python3 -m unittest discover -s tests -t .` las corre todas, y
`python3 tests/correr.py 05` solo las de una etapa. Cada caso es un programa en `tests/casos/<etapa>/` con lo que debe
pasar escrito en sus comentarios:

- `// imprime: x` es una línea que el programa debe escribir en la salida estándar, en orden.
- `// error: [línea 3] Error: mensaje` es una línea exacta que debe salir en la salida de errores.
- `// error-línea: 3` pide una línea de la salida de errores que empiece con `[línea 3] Error` (sin fijar el resto).
- `// código: 65` es el código de salida (si no está, es 0).

Las etapas van en orden y cada una usa lo de las anteriores. No cambies las pruebas.

## Salida y errores

- Un programa que corre bien termina con código 0.
- Errores de compilación (léxicos, de sintaxis o de resolución): se informan **todos** antes de ejecutar nada, uno por
  línea en la salida de errores, con el formato `[línea N] Error: mensaje` (los de sintaxis pueden decir lo que quieras
  después de `Error`), y el código de salida es 65. Tras un error de sintaxis el analizador se recupera en el siguiente
  `;` o al comienzo de la siguiente declaración, y sigue buscando errores.
- Error en tiempo de ejecución: `[línea N] Error: mensaje` (N es la línea del operador, del nombre o del token que
  falló; en una llamada, la del `(` que la abre; en un índice, la del `[`; en una propiedad, la del nombre de la propiedad), se detiene el programa y el código es 70. Lo que ya se imprimió queda impreso.
- Sin argumentos: `Uso: python3 -m pampa archivo.pampa` en la salida de errores y código 64. Archivo que no existe:
  `Error: no se pudo abrir 'ruta'` y código 66.

## 01 léxico

- Comentarios: `//` hasta el fin de la línea. Espacios, tabuladores y saltos de línea separan.
- Números: `12`, `3.5` (no hay `.5` ni `5.`). Todos son números de punto flotante.
- Textos: `"..."`, pueden ocupar varias líneas. Escapes: `\n`, `\t`, `\"`, `\\`. Cualquier otro escape: error
  `escape inválido: '\x'` (con la letra que venga). Sin cerrar: `cadena sin cerrar` en la línea donde empieza; esa
  cadena no produce ningún token (el resto del archivo queda dentro de ella).
- Identificadores: letras (incluidas `áéíóúüñ` y sus mayúsculas), dígitos y `_`, sin empezar con dígito.
- Palabras reservadas: `var func retornar si sino mientras para romper continuar clase este super verdadero falso
  nulo imprimir y o intentar capturar lanzar`.
- Símbolos: `( ) { } [ ] , . ; : + - * / % ! = == != < <= > >=`.
- Cualquier otro carácter: error `carácter inesperado: '@'`, y se sigue leyendo.
- Las pruebas de esta etapa usan `imprimir` con literales simples (`imprimir 3;`, `imprimir "a";`).

## 02 expresiones

- `imprimir expr;` escribe el valor y un salto de línea.
- Literales: números, textos, `verdadero`, `falso`, `nulo`. Agrupación con paréntesis.
- Precedencia de menor a mayor: `o`, `y`, `== !=`, `< <= > >=`, `+ -`, `* / %`, unarios `! -`, llamada/índice/propiedad.
  Los binarios asocian a la izquierda.
- `+`: dos números (suma) o dos textos (concatena); si no, `los operandos de + deben ser dos números o dos textos`.
- `- * / %`: solo números, si no `los operandos deben ser números`. División o resto por cero: `división por cero`.
  `%` da el resto con el signo del dividendo (`-7 % 3` es `-1`).
- `-x` solo con número: `el operando debe ser un número`. `!x` da el lógico contrario de su veracidad.
- `< <= > >=`: dos números o dos textos (orden lexicográfico); si no, `no se pueden comparar estos valores`.
- `==` y `!=`: sin conversión de tipos (`1 == "1"` es falso); números y textos por valor; listas, diccionarios, funciones,
  clases e instancias por identidad.
- Veracidad: `falso` y `nulo` son falsos; todo lo demás (incluidos `0` y `""`) es verdadero.
- Cómo se escribe un valor: un número entero sin decimales (`3`, `-2`), si no con la representación más corta que lo
  recupera (`0.1`, `2.5`, `0.30000000000000004`); textos tal cual; `verdadero`, `falso`, `nulo`.

## 03 variables y bloques

- `var x = expr;` o `var x;` (vale `nulo`). Asignación `x = expr` es una expresión que vale lo asignado y asocia a la
  derecha. Lado izquierdo inválido: error de sintaxis.
- Bloques `{ ... }` con alcance léxico; una variable interna oculta a la de afuera.
- Leer o asignar una variable que no existe: `variable 'x' no definida` (en ejecución).
- En el alcance global se puede volver a declarar una variable. En un bloque o función no: error de compilación
  `ya existe una variable 'x' en este alcance`.
- En un bloque, leer una variable en su propio inicializador: error de compilación
  `no se puede leer 'x' en su propio inicializador`.

## 04 control

- `si (cond) sent sino sent` (el `sino` va con el `si` más cercano), `mientras (cond) sent`,
  `para (inicio; cond; incremento) sent` (cada parte es opcional; `inicio` puede ser `var`; su variable es local al
  ciclo).
- `romper;` sale del ciclo más interno; `continuar;` salta a la siguiente vuelta (en `para`, corre el incremento). Fuera de
  un ciclo: error de compilación `'romper' fuera de un ciclo` / `'continuar' fuera de un ciclo`.
- `a y b`, `a o b`: cortocircuito, y valen el operando que decidió (`nulo o 3` es `3`).

## 05 funciones

- `func nombre(a, b) { ... }` declara. `retornar expr;` o `retornar;` (`nulo`). Sin `retornar`, vale `nulo`.
- Llamar con otra cantidad de argumentos: `se esperaban 2 argumentos y llegaron 1` (singular `1 argumento` cuando se
  espera uno: `se esperaba 1 argumento y llegaron 2`). Llamar algo que no es función ni clase:
  `solo se pueden llamar funciones y clases`.
- `retornar` fuera de una función: error de compilación `'retornar' fuera de una función`.
- Se escriben como `<func nombre>`.
- Funciones nativas: `largo(x)` (texto, lista o diccionario; si no `largo no acepta este valor`), `texto(x)` (como se
  escribe), `numero(t)` (texto a número, `"3.5"` → `3.5`; si no se puede: `no es un número: 'abc'`), `tipo(x)` →
  `"número" "texto" "lógico" "nulo" "función" "clase" "instancia" "lista" "diccionario"`. Se escriben `<func nativa>`.
- Recursión: al menos 3000 llamadas anidadas. Una recursión sin fin termina con `desbordamiento de pila` (error en
  tiempo de ejecución), nunca con un error de Python.

## 06 clausuras

- Las funciones capturan las variables del alcance donde se declararon (por referencia: ven sus cambios).
- La resolución es léxica y estática: un nombre se refiere siempre a la misma declaración, aunque después se declare otra
  con el mismo nombre en un bloque que lo rodea.
- Funciones anónimas: `func (a) { ... }` es una expresión. Se escriben `<func anónima>`.

## 07 clases

- `clase Nombre { metodo(a) { ... } }`. `Nombre(args)` crea una instancia y llama a `iniciar` si existe (con sus
  argumentos y su aridad; sin `iniciar`, cero argumentos).
- `obj.campo` lee un campo, o si no hay, un método ligado a `obj`; si no existe: `propiedad 'campo' no definida`.
  `obj.campo = v` crea o cambia un campo. En algo que no es instancia: `solo las instancias tienen propiedades`.
- `este` dentro de un método es la instancia. Fuera de una clase: error de compilación
  `no se puede usar 'este' fuera de una clase`.
- `iniciar` siempre devuelve la instancia (también si se llama de nuevo). `retornar valor;` dentro de `iniciar`: error de
  compilación `no se puede retornar un valor desde 'iniciar'` (`retornar;` sí se puede).
- Se escriben `<clase Nombre>` y `<instancia de Nombre>`.

## 08 herencia

- `clase B < A { ... }`: B hereda los métodos de A y puede redefinirlos. `super.metodo(...)` llama al de la superclase,
  ligado a `este`.
- `clase A < A`: error de compilación `una clase no puede heredar de sí misma`. Heredar de algo que no es clase: error en
  ejecución `solo se puede heredar de una clase`.
- `super` fuera de una clase: `no se puede usar 'super' fuera de una clase`; en una clase sin superclase:
  `no se puede usar 'super' en una clase sin superclase` (los dos de compilación).

## 09 listas

- Literal `[1, "a", [2]]`, índice `l[i]` y asignación `l[i] = v`. El índice debe ser entero (`el índice debe ser un
  entero`); negativos cuentan desde el final (`-1` es el último); fuera de rango: `índice fuera de rango`.
- Métodos: `l.agregar(x)` (agrega al final, vale `nulo`), `l.sacar()` (quita y devuelve el último; vacía:
  `la lista está vacía`), `l.contiene(x)` (con `==`).
- Se escriben `[1, "a", nulo]` (los textos con comillas, separados por `, `).
- Indexar otra cosa: `solo se pueden indexar listas, diccionarios y textos`.
- Propiedad que no existe en una lista, texto o diccionario: `propiedad 'x' no definida`.

## 10 textos

- `t[i]` da un texto de un carácter (mismas reglas de índice). `t[i] = v`: `los textos no se pueden modificar`.
- Métodos: `t.mayusculas()`, `t.minusculas()`, `t.partir(sep)` (lista de textos; `sep` vacío: `separador vacío`),
  `t.contiene(sub)`, `t.reemplazar(viejo, nuevo)` (todas las apariciones).
- Llamar un método nativo con otra aridad da el mismo error que una función.

## 11 diccionarios

- Literal `{"a": 1, 2: "dos"}`. Claves: textos o números; otra cosa: `clave inválida`. `d[k]` lee (si no está:
  `clave no encontrada: "k"`, la clave escrita como en una lista) y `d[k] = v` escribe.
- Métodos: `d.tiene(k)`, `d.quitar(k)` (devuelve el valor; si no está, el mismo error de clave), `claves(d)` (función
  nativa: lista de claves en orden de inserción; con otra cosa, `claves no acepta este valor`).
- Se escriben `{"a": 1, 2: "dos"}` en orden de inserción; `{}` vacío.

## 12 excepciones

- `lanzar expr;` lanza cualquier valor. `intentar { ... } capturar (e) { ... }`: si el bloque lanza, `e` es el valor
  lanzado; un error en tiempo de ejecución también se captura y `e` es su mensaje (texto, sin `[línea N] Error: `).
- Sin capturar: `[línea N] Error: excepción no capturada: valor` (N es la línea del `lanzar`) y código 70.
- `romper`, `continuar` y `retornar` atraviesan un `intentar` sin ser capturados.

## 13 errores de sintaxis

- Los errores de sintaxis informan la línea del token donde se detectan. El fin del archivo está en la línea que
  resulta de contar sus saltos de línea más uno (un archivo de 4 líneas que termina en salto de línea acaba en la 5).
- El analizador se recupera y sigue: un programa con tres sentencias malas informa tres errores.
- Los errores léxicos y de sintaxis salen juntos, en orden de línea. Si hubo alguno, no se resuelve ni se ejecuta. Si no,
  se informan los de resolución (todos), y si hubo alguno tampoco se ejecuta.

## 14 programas

Programas más largos que combinan todo lo anterior (algoritmos, estructuras de datos, simulaciones).
