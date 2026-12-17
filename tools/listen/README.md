# Freefall sin manos (`freefall listen`)

El micrófono queda siempre abierto: cada orden dirigida al agente se ejecuta,
una detrás de otra, hasta que terminas la sesión. Como OpenAI Skydive: sin
pulsar tecla por orden.

- **Esc dos veces** detiene la orden ACTUAL (la sesión sigue escuchando).
- **Ctrl+C / SIGTERM** termina la sesión limpiamente (suelta teclas retenidas).
- Mientras Freefall trabaja, lo que digas se trata como **corrección** de la
  orden en curso; «para», «stop», «detente», «cancela», «basta» o «cancel»
  **interrumpen** la orden.
- **Mitad duplexer**: mientras Freefall habla (Piper), el micrófono se ignora
  (+300 ms de cola), nunca oirá su propia voz como orden. Con auriculares
  Bluetooth la política se invierte (no hay eco): ver «Auriculares Bluetooth».
- **Palabra clave**: una frase FINAL que no empieza con la palabra clave
  (`--wake`) NUNCA se descarta en silencio: queda en el registro (`heard`
  kind `no_wake`), se imprime `(sin «freefall», ignorado): …` y las palabras
  + un hint («empieza con «Freefall»») se ven ~4 s en el estado compartido y
  la barra. Jamás se ejecutan como orden.

## Uso

```sh
tools/listen/freefall-listen                    # modo LIVE, español
tools/listen/freefall-listen --wake freefall    # solo «freefall, abre Firefox»
tools/listen/freefall-listen --lang en          # STT y TTS en inglés
```

El lanzador (`freefall-listen`) copia a `freefall-local`: clave de ninfer,
modelo de :8084, arranca el servidor de voz local (`freefall-stt`) y ejecuta
`freefall listen --live --yes-live`. **Siempre es LIVE**: mueve el ratón y
tecea en esta máquina. Para probar sin inyectar nada:

```sh
freefall run --voice --dry-run                          # una orden, como siempre
.venv/bin/python -m freefall.cli listen --dry-run       # sesión completa, sin inyectar
```

La primera orden puede tardar en oírse mientras el modelo STT carga
(arranque en frío del servidor local).

## Reglas por voz

Puedes dejar reglas fijas: una frase o un sonido dispara una acción guardada
**sin gastar ninguna llamada al modelo**. Las reglas viven solo en la sesión
(**no se persisten**: al terminar `freefall listen`, desaparecen; se
redefinen en cada sesión).

### Frases

«A partir de ahora, cuando diga X, Y» (o «desde ahora cuando diga X, Y»; en
inglés «from now on, when(ever) I say X, Y» / «every time I say X, Y»):

```
«A partir de ahora, cuando diga "abre firefox", pulsa enviar»
«Desde ahora cuando diga cierra chrome, borra el historial»
«From now on, whenever I say open firefox, hit send»
```

- Entre la frase X y la acción Y hace falta una coma, **salvo que X vaya
  entre comillas** (entonces la coma es opcional): sin ella no se puede saber
  dónde acaba X.
- Al crear una regla se imprime `rule: when "X" -> Y` y el estado lo anuncia
  («Vale: cuando digas X, Y»); **la regla NO se ejecuta como orden**.
- Después, di X (suelta, sin comillas) y su acción Y corre como si la hubieras
  dicho tú: primero a `instant.match` (teclas directas, sin modelo) y solo si
  no hay, al planificador. Máximo 10 reglas; si repites el disparador, la
  nueva manda.

### Sonidos (chasquido / palmada)

«Chasquee los dedos» y «dé una palmada» (EN: «snap my fingers» / «clap»)
mapean al **mismo evento interno** (`"snap"`): un único detector de sonidos
cortos. El detector solo se activa **si existe al menos una regla de sonido**
(sin regla, cero coste y cero falsos disparos):

- Cada detección se registra con sus medidas (`snap: jump … dB, decay … dB,
  zcr …`) para poder calibrar en vivo.
- Mientras el VAD habla, el detector se salta los fotogramas: un chasquido
  dentro de tu voz nunca cuenta. Periodo de refractario de 1 s: dos chasquidos
  seguidos son un solo evento.

**Calibración** (todos los umbrales son campos del dataclass
`TransientSnapDetector` en `src/freefall/audio/transient.py`):

| Umbral | Defecto | Qué hace |
|---|---|---|
| `jump_db` | 20.0 | salto de RMS del fotograma sobre la mediana de los 200 ms previos |
| `min_dbfs` | -30.0 | nivel absoluto mínimo (un clic de teclado suele quedar por debajo) |
| `decay_db` | 12.0 | la energía debe caer al menos esto en… |
| `decay_window_s` | 0.080 | …80 ms tras el inicio (descarta voz y tonos sostenidos) |
| `min_zcr` | 0.25 | cruce por cero del inicio: ancho de banda (descarta voz) |
| `refractory_s` | 1.0 | silencio forzado tras un evento |

Sube `jump_db` o `min_dbfs` si se dispara solo; bájalos si no oye tus
chasquidos. El log de cada detección te dice qué medida se acercó.

### Olvidar y listar

- «Olvida las reglas» / «borra las reglas» / «forget the rules»: borra todas
  las reglas de la sesión.
- «Qué reglas hay» / «what rules»: las imprime y las escribe en `say`.

## Confirmaciones por voz

En modo hands-free **ninguna pregunta termina en un prompt `[y/N]` en el
terminal** (el usuario está en otra parte de la casa). Cuando el gate
confirma (cierre de ventana, `cmd+q`, riesgo alto) o el modelo pregunta
`ask "..."`, Freefall:

1. **pregunta por voz** en el idioma de la sesión («¿Cierro la ventana o la
   aplicación? Di sí o no.»; para un `ask`, la pregunta del modelo tal cual).
   Nunca lee coordenadas: es oído, no leído;
2. **abre además el diálogo del escritorio** (el mismo de siempre, con el
   recorte de la pantalla cuando hay un punto conocido) cuando hay uno
   disponible (Wayland + zenity). **Gana la primera respuesta**: si
   contestas por voz, el diálogo se cierra; si haces clic, la espera de voz
   se cancela;
3. espera tu respuesta **por voz**: la siguiente frase que oye es la
   respuesta — **no** es una orden, **no** es una corrección, **no** es una
   regla. Sí: «sí», «vale», «venga», «adelante», «hazlo», «confirmo»,
   «correcto», «claro», «ok», «yes», «yeah», «yep», «sure», «go ahead»,
   «do it». No: «no», «nope», «cancela», «cancelar», «para», «espera»,
   «mejor no», «déjalo», «don't», «stop», «cancel». Tolerantes a mayúsculas,
   acentos y puntuación, y a hasta 3 palabras de relleno: «sí, ciérrala» es
   un sí; «no, la otra» es un no **y** «la otra» pasa como corrección de la
   orden en curso;
4. si no te entiende, **lo vuelve a preguntar una vez** («No te he
   entendido: ¿sí o no?») y al segundo intento sin respuesta clara cuenta
   como **NO**;
5. **30 s sin respuesta tras la pregunta** (tope duro de 60 s desde que se
   preguntó) -> NO, dicho en voz alta («Vale, no lo hago.» / «OK, I won't.»).
   **Esc dos veces** -> NO inmediato. La ranura de respuesta se abre en cuanto
   se pregunta: una respuesta oída mientras la pregunta aún se habla cuenta
   (config `listen_answer_timeout_s`);

El estado compartido marca `phase: "confirming"`, `say` con la pregunta y
`prompt` con lo que hay que responder («sí / no»), para que el overlay la
muestre y la barra pregunte por ti; `prompt` se borra en cuanto se oye una
respuesta.

## Auriculares Bluetooth

Un auricular Bluetooth tiene dos perfiles y cuál está activo depende de si
el micrófono está abierto:

- **A2DP** (solo reproducción): audio estéreo de alta calidad y baja latencia
  (~0,5 s medido en esta máquina).
- **HFP / headset-head-unit** (bidireccional): al abrirse el micrófono
  (`pw-record`), PipeWire cambia el auricular a HFP. Baja la calidad del audio
  y **crece la latencia de reproducción** (~3 s medido; en sesiones largas la
  pregunta hablada se oía ~20 s después de aparecer como texto).

El mitad duplexer agrava el problema: mientras Freefall habla suelta el
micrófono, así que el auricular se queda en HFP y la ventana de respuesta se
cierra antes de que oigas la pregunta. **Con auriculares no hay eco, así que
soltar el micrófono no sirve de nada.**

### Política automática

`listen_half_duplex` en la config (o CLI `--half-duplex`) elige la política:

- `"auto"` (defecto): lee el sink PipeWire por defecto **una sola vez al
  arrancar** (`wpctl inspect @DEFAULT_AUDIO_SINK@`; si falla, se reintenta una
  vez al segundo y `pw-dump` es la segunda fuente). Si es un sink Bluetooth
  (`node.name` que empieza por `bluez_output`, EN cualquier perfil:
  `a2dp-sink` o `headset-head-unit`) o un dispositivo puesto
  (`device.form-factor` en `headset`/`headphone`/`hands-free`), el mitad
  duplexer queda **apagado** (micrófono siempre abierto); si no, **encendido**.
  Si el sink no se puede leer, se queda **encendido** (seguro ante el eco).
- `"on"` / `"off"`: fuerzan la política.

La decisión y los hechos del sink (idioma, palabra clave, fuente del
micrófono, `node.name` + form-factor del sink, modo y decisión) quedan en el
registro como evento `listen_setup`. La decisión se imprime al arrancar:
«micro siempre abierto (auriculares)» o «micro silenciado mientras hablo
(altavoces)»; cuando «auto» no pudo leer el sink y cayó al valor seguro, la
línea lleva el motivo («… no pude leer el sink: <razón>»).

### Lo mejor: un micrófono aparte

Para la mejor calidad de voz y latencia, usa un **micrófono aparte** (uno USB
o la webcam): el auricular se queda en A2DP (audio de calidad, baja latencia)
y el micrófono no fuerza HFP. `FREEFALL_MIC_SOURCE` lo elige —el nombre de
nodo o dispositivo que se pasa a `pw-record --target`—:

```sh
FREEFALL_MIC_SOURCE=<nodo-o-dispositivo> freefall listen
```

Encuentra el nodo con `wpctl status` o `pw-dump`.

## Estado compartido (para el overlay)

Mientras corre, Freefall escribe `$XDG_RUNTIME_DIR/freefall/status.json`
(atómico, ≤2 KB, texto sin confianza como texto plano): `phase`
(idle|listening|hearing|thinking|acting|speaking|confirming|stopped),
`partial` (lo que va oyendo), `task`, `action`, `say` y `result`
(done|failed|stopped|unverified). Opcionales: `prompt` (lo que hay que
responder mientras hay una pregunta) y `hint` (lo que la barra muestra
después de unas palabras que le faltaron la palabra clave, ~4 s). Se marca
`stopped` al salir; si `ts` envejece (30 s fuera de idle/listening, 120 s en
idle/listening) el lector debe dar la sesión por muerta. Contrato completo en
`src/freefall/status.py`.

## Requisitos

Como `freefall run --voice`: PipeWire (`pw-record`), el servidor STT local
(`tools/local-stt`) y Piper (`tools/local-tts`, `say_command` en la config).
Idioma de voz: `FREEFALL_UI_LANG` lo exporta el propio `listen`
(`--lang`), Piper elige la voz.