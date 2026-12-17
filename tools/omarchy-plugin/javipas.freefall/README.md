# Freefall en la barra de Omarchy

Widget de barra (Omarchy shell / Quickshell) que muestra en vivo lo que
Freefall oye, piensa, ejecuta y dice, como las burbujas de transcripción de
Skydive: un icono por fase más el texto con el que está trabajando. Un clic
con el botón izquierdo abre una tarjeta con la tarea completa, la última
acción, la última frase dicha, el resultado y el idioma.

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
| `confirming` | signo de interrogación, en color de urgencia | «Confirmando» |
| `idle` | micrófono | «Inactivo» |
| `stopped` | micrófono tachado, atenuado | «Detenido» |

El texto de la barra se recorta a ~60 caracteres. Si el archivo falta, no se
puede leer o su `ts` envejece (más de 30 s fuera de `idle`/`listening`, más de
120 s dentro), el widget se oculta por completo.

## El archivo de estado (contrato)

Lo escribe Freefall (rama `ff/*` del cerebro) y lo lee este widget:

```json
{"v": 1, "ts": 1797400000.12, "pid": 12345,
 "phase": "idle|listening|hearing|thinking|acting|speaking|confirming|stopped",
 "lang": "es", "partial": "texto que va oyendo", "task": "orden actual o vacía",
 "action": "última línea ejecutada, p.ej. click 950 57", "say": "última frase dicha",
 "result": "done|failed|stopped|unverified|"}
```

Escritura atómica (`status.json.tmp` + `os.replace`), UTF-8, como máximo
2 KB, cada cadena truncada a 200 caracteres. `ts` es el `time.time()` de la
escritura; Freefall lo refresca al menos cada 10 s mientras corre (latido) y
escribe la fase `stopped` al salir limpiamente.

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

## Probar sin Freefall

`tools/omarchy-plugin/fake-status.sh` escribe muestras reales de cada fase:

```sh
tools/omarchy-plugin/fake-status.sh hearing          # en la ruta del contrato
tools/omarchy-plugin/fake-status.sh markup           # muestra con markup
tools/omarchy-plugin/fake-status.sh samples          # un archivo por fase en
                                                     # $XDG_RUNTIME_DIR/freefall/samples
```

Para mirar el widget sin tocar la barra en ejecución, `omarchy agent look
plugin` lo dibuja en una tira de barra con el tema actual y reporta errores
QML; `--set statusPath=` apunta a una muestra:

```sh
omarchy agent look plugin tools/omarchy-plugin/javipas.freefall \
  --set statusPath=$XDG_RUNTIME_DIR/freefall/samples/hearing.json
```

## Requisitos

- Omarchy con su shell (Quickshell) y una Nerd Font activa en la barra.
- Interfaz en español o inglés: los textos del plugin viven en `i18n/`
  (`en.json`, `es.json`) y siguen el idioma del sistema; los demás idiomas
  caen en inglés.
