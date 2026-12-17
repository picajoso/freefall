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
  (+300 ms de cola), nunca oirá su propia voz como orden.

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

## Estado compartido (para el overlay)

Mientras corre, Freefall escribe `$XDG_RUNTIME_DIR/freefall/status.json`
(atómico, ≤2 KB, texto sin confianza como texto plano): `phase`
(idle|listening|hearing|thinking|acting|speaking|confirming|stopped),
`partial` (lo que va oyendo), `task`, `action`, `say` y `result`
(done|failed|stopped|unverified). Se marca `stopped` al salir; si `ts` envejece
(30 s fuera de idle/listening, 120 s en idle/listening) el lector debe dar la
sesión por muerta. Contrato completo en `src/freefall/status.py`.

## Requisitos

Como `freefall run --voice`: PipeWire (`pw-record`), el servidor STT local
(`tools/local-stt`) y Piper (`tools/local-tts`, `say_command` en la config).
Idioma de voz: `FREEFALL_UI_LANG` lo exporta el propio `listen`
(`--lang`), Piper elige la voz.