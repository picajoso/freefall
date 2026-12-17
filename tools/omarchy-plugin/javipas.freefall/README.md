# Freefall en la barra de Omarchy

Widget de barra (Omarchy shell / Quickshell) que muestra en vivo lo que
Freefall oye, piensa, ejecuta y dice, como las burbujas de transcripción de
Skydive: un icono por fase más el texto con el que está trabajando. Un clic
con el botón izquierdo abre una tarjeta con la tarea completa, la última
acción, la última frase dicha, lo que hay que responder, el resultado y el
idioma.

Además del widget de barra, el plugin trae un segundo punto de entrada: un
servicio (`Service.qml`, tipo `service`, siempre cargado) que dibuja un halo
blanco pulsante alrededor de la ventana sobre la que Freefall pregunta o
actúa — ver «Resaltado de la ventana objetivo» más abajo.

Lee `$XDG_RUNTIME_DIR/freefall/status.json`, el archivo de estado que Freefall
escribe; no ejecuta ningún proceso externo ni sondea nada.

## Instalar

```sh
# 1. Enlazar el plugin al directorio de plugins de Omarchy
ln -s <repo>/tools/omarchy-plugin/javipas.freefall ~/.config/omarchy/plugins/javipas.freefall

# 2. Validar el manifiesto contra el esquema de Omarchy
omarchy plugin validate ~/.config/omarchy/plugins/javipas.freefall

# 3. Colocarlo en la barra
omarchy bar put javipas.freefall --section center
```

Al guardar cualquier archivo del plugin, la barra lo recarga sola; si algo no
aplica, `omarchy-shell shell reloadPlugins` fuerza la recarga.

El servicio del resaltado no necesita ningún paso: el manifiesto lo declara
`service` con `keepLoaded: true` y el shell lo carga solo al activar el
plugin.

## Fases e iconos

Iconos Nerd Font (`md-`, Material Design) con el nombre de la fase y el texto
vivo:

| Fase | Icono | Texto en la barra |
| --- | --- | --- |
| `listening` | micrófono | «Escuchando» |
| `hearing` | micrófono + ondas | `partial` (lo que va oyendo) |
| `thinking` | cerebro | `task` (y `action` en el tooltip) |
| `acting` | cursor haciendo clic | `task` (y `action` en el tooltip) |
| `speaking` | altavoz | `say` (la última frase dicha) |
| `confirming` | signo de interrogación, en color de urgencia | la pregunta recortada + «— responde: sí / no» (el `prompt`) |
| `idle` | micrófono | «Inactivo» |
| `stopped` | micrófono tachado, atenuado | «Detenido» |

El texto de la barra se recorta a ~60 caracteres. Con una pregunta abierta,
esa misma cota se reparte: la pregunta es lo que cede primero (se recorta con
elipsis) y el `prompt` —corto— se ve siempre entero. Igual con el `hint` de
una palabra clave faltante: las palabras oídas ceden y el hint se ve entero.
Si el archivo falta, no se puede leer o su `ts` envejece (más de 30 s fuera de
`idle`/`listening`, más de 120 s dentro), el widget se oculta por completo.

## Resaltado de la ventana objetivo

Cuando Freefall pregunta «¿Cierro la ventana X?» o actúa sobre una ventana,
saberlo en la barra no basta: hay que VER cuál. El servicio `Service.qml`
dibuja un halo blanco alrededor de esa ventana mientras la pregunta espera
respuesta.

Cuándo aparece: el archivo de estado está fresco (las mismas reglas de
staleness que la barra: más de 30 s sin refrescarse fuera de `idle`/
`listening`, más de 120 s dentro), la fase es `confirming` o `acting`, y el
archivo trae un `target` válido. En cuanto `target` desaparece —o el archivo
envejece— el halo se desvanece al instante. Mientras está oculto no corre
nada propio: solo el visor de archivos y el tic de 2 s de `StatusSource`, el
mismo mecanismo que usa la barra (código compartido entre los dos puntos de
entrada).

Cómo se ve:

- **Forma**: rectángulo redondeado que iguala `decoration:rounding` de
  Hyprland (se lee una sola vez al cargar el plugin; si Hyprland no responde,
  redondeo 10). Un borde blanco nítido de ~3 px traza el marco a ~4 px de
  distancia y dos anillos más finos y tenues (~12 px de alcance total) hacen
  que la luz se desvanezca hacia el escritorio en vez de terminar en un borde
  duro.
- **Movimiento**: la opacidad respira entre 0.35 y 1.0, ~1.2 s por medio
  ciclo, con `Easing.InOutSine`; entra con un fundido de 180 ms y sale en
  120 ms. Con las animaciones desactivadas (`animations:enabled false` de
  Hyprland) el halo queda encendido fijo al 70 %, sin respirar. Nada escala
  desde cero: el halo aparece en su sitio, alrededor del marco que marca.
- **Etiqueta**: una píldora con el nombre de la ventana (`target.label`)
  junto al borde superior del halo, recortada con elipsis a 60 caracteres y
  sujeta dentro de la pantalla.

Cómo se superpone: un `PanelWindow` por pantalla —capa `Overlay`, sin foco de
teclado, sin zona exclusiva y con `mask` vacío—, así cada clic atraviesa la
superficie y llega a la ventana de abajo. Las coordenadas de `target` son
globales (las mismas `at`/`size` de `hyprctl clients -j`); cada pantalla resta
su propio origen para mapearlas, así que funciona con varios monitores: la
pantalla que contiene el rectángulo dibuja el halo completo, una ventana a
medio camino entre dos salidas se ilumina en las dos, y las pantallas que el
objetivo no toca se quedan ocultas.

## El archivo de estado (contrato)

Lo escribe Freefall (rama `ff/*` del cerebro) y lo lee este widget:

```json
{"v": 1, "ts": 1797400000.12, "pid": 12345,
 "phase": "idle|listening|hearing|thinking|acting|speaking|confirming|stopped",
 "lang": "es", "partial": "texto que va oyendo", "task": "orden actual o vacía",
 "action": "última línea ejecutada, p.ej. click 950 57", "say": "última frase dicha",
 "result": "done|failed|stopped|unverified|",
 "target": {"x": 12, "y": 56, "w": 1261, "h": 1372, "label": "Firefox"},
 "prompt": "sí / no",
 "hint": "empieza con «Freefall»"}
```

Escritura atómica (`status.json.tmp` + `os.replace`), UTF-8, como máximo
2 KB, cada cadena truncada a 200 caracteres. `ts` es el `time.time()` de la
escritura; Freefall lo refresca al menos cada 10 s mientras corre (latido) y
escribe la fase `stopped` al salir limpiamente.

`target` es opcional y la versión del esquema sigue siendo 1: los lectores lo
ignoran si falta. `{x, y, w, h}` son el rectángulo de la ventana en
coordenadas globales de Hyprland (las `at`/`size` de `hyprctl clients -j`) y
`label` es el nombre corto de la ventana (≤60 caracteres). Freefall lo escribe
mientras hay una pregunta por confirmar o una acción por ejecutar y lo borra
en cuanto terminan; el resaltado lo sigue al instante.

`prompt` es opcional (la versión del esquema sigue siendo 1): lo que la barra
le pide decir al usuario mientras hay una pregunta por confirmar — «sí / no»
(o «sí / no / sí a todas» cuando la respuesta bulk aplica). Es una cadena
corta de texto no confiable (≤40 caracteres) que se dibuja con
`Text.PlainText`; Freefall la escribe junto a `say` mientras la pregunta está
abierta y la borra en cuanto se oye una respuesta (la clave sale del
documento, no queda en `null`).

`hint` es opcional (la versión del esquema sigue siendo 1): lo que la barra
muestra DESPUÉS de unas palabras que le faltaron la palabra clave — las
palabras oídas (en `partial`, fase `listening`) más un hint en el idioma de
la sesión («empieza con «Freefall»»; EN «start with «Freefall»»). Misma
cota que `prompt` (≤40 caracteres, texto no confiable, `Text.PlainText`);
Freefall lo escribe ~4 s tras el fallo y lo borra solo (con las palabras,
salvo que el micrófono ya haya escrito un `partial` más nuevo).

## Texto no confiable

Todo el contenido del archivo viene del habla y del modelo, así que se trata
como no confiable:

- El widget valida los tipos JSON antes de mostrar nada: campos que no son
  cadenas se vuelven vacías, y un archivo ilegible, de otra versión o con una
  fase desconocida oculta el widget en vez de dibujar basura.
- Cada cadena se acota a 200 caracteres aunque el escritor ya la haya
  truncado.
- Todo `Text` del plugin usa `textFormat: Text.PlainText`; una muestra con
  forma de markup (`<img src=x onerror=alert(1)> & <b>…</b>`) se dibuja
  literalmente.
- El botón de la barra y el tooltip son componentes de Omarchy cuyo formato
  de texto el plugin no puede fijar, así que su contenido pasa antes por un
  helper local que neutraliza `<`, `>` y `&`.
- El `target.label` del resaltado sigue el mismo camino: se acota a 60
  caracteres, se neutraliza el markup y se dibuja con `Text.PlainText` dentro
  de la píldora.
- El `prompt` de la barra se valida como cadena y se acota a 40 caracteres
  (la cota del contrato); un valor ausente, nulo o que no es cadena se lee
  como vacío y la barra vuelve al nombre de la fase en vez de dibujar basura.
- El `hint` recorre el mismo camino: cadena ≤40 caracteres, ausente/nulo/no
  cadena se lee como vacío.

## Probar sin Freefall

`tools/omarchy-plugin/fake-status.sh` escribe muestras reales de cada fase:

```sh
tools/omarchy-plugin/fake-status.sh hearing          # en la ruta del contrato
tools/omarchy-plugin/fake-status.sh markup           # muestra con markup
tools/omarchy-plugin/fake-status.sh no-wake           # palabras sin palabra clave + hint
tools/omarchy-plugin/fake-status.sh confirming-target  # fase confirming + prompt
                                                      # + target sobre la ventana
                                                      # enfocada
tools/omarchy-plugin/fake-status.sh samples          # un archivo por fase en
                                                     # $XDG_RUNTIME_DIR/freefall/samples
```

Para mirar el widget sin tocar la barra en ejecución, `omarchy agent look
plugin` lo dibuja en una tira de barra con el tema actual y reporta errores
QML; `--set statusPath=` apunta a una muestra:

```sh
omarchy agent look plugin tools/omarchy-plugin/javipas.freefall \
  --set statusPath=$XDG_RUNTIME_DIR/freefall/samples/hearing.json

# la pregunta con su prompt («— responde: sí / no»):
omarchy agent look plugin tools/omarchy-plugin/javipas.freefall \
  --set statusPath=$XDG_RUNTIME_DIR/freefall/samples/confirming-target.json

# las palabras que le faltaron la palabra clave, con su hint
# («empieza con «Freefall»») después:
omarchy agent look plugin tools/omarchy-plugin/javipas.freefall \
  --set statusPath=$XDG_RUNTIME_DIR/freefall/samples/no-wake.json
```

La muestra `confirming*` envejece a los 30 s (la misma regla de staleness del
widget), así que volvé a escribirla justo antes de renderizarla si tarda.

`omarchy agent look plugin` solo dibuja el widget de barra (`entryPoints.barWidget`):
nunca carga `Service.qml`, así que el resaltado no
se puede previsualizar con agent look. Para verlo hay que instalar el plugin
(pasos de «Instalar»), ejecutar `fake-status.sh confirming-target` y mirar el
halo alrededor de la ventana enfocada.

## Requisitos

- Omarchy con su shell (Quickshell) y una Nerd Font activa en la barra.
- Interfaz en español o inglés: los textos del plugin viven en `i18n/`
  (`en.json`, `es.json`) y siguen el idioma del sistema; los demás idiomas
  caen en inglés.
