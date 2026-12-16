# Local text-to-speech for Freefall (Linux)

`freefall_say.py` speaks each `say` line of the model with
[Piper](https://github.com/OHF-Voice/piper1-gpl) on the CPU (about 0.15 s for
6 s of speech) and plays it with PipeWire's `pw-play`.

```sh
uv venv -p 3.12 ~/.local/share/freefall-tts/venv
uv pip install --python ~/.local/share/freefall-tts/venv/bin/python piper-tts
~/.local/share/freefall-tts/venv/bin/python -m piper.download_voices \
  --download-dir ~/.local/share/freefall-tts/voices es_ES-sharvard-medium en_US-lessac-medium
```

In `~/.config/freefall/config.toml`:

```toml
say_command = "/home/YOU/.local/share/freefall-tts/venv/bin/python -I /home/YOU/freefall/tools/local-tts/freefall_say.py"
```

Language: `FREEFALL_UI_LANG=es|en` (the dictation launcher sets it). Voices:
`FREEFALL_TTS_VOICE_ES`, `FREEFALL_TTS_VOICE_EN`.

Multi-speaker voices take a `:speaker` suffix — a name from the voice's
`speaker_id_map` in its `.onnx.json` (e.g. `:F` or `:M`) or a speaker
number:

```sh
FREEFALL_TTS_VOICE_ES=es_ES-sharvard-medium:M freefall_say.py
```

The Spanish default is `es_ES-sharvard-medium:F`. An unknown speaker name
or an out-of-range number warns on stderr and falls back to speaker 0.
