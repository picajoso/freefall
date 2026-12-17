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

## Bluetooth warm-up

A Bluetooth sink resuming from suspend swallows the first words of the
speech (the 6th real session: Piper ran, the transport was re-acquiring, the
user heard nothing). So `freefall_say.py` writes a short silence in front of
the speech in the WAV: `FREEFALL_TTS_LEAD_MS` milliseconds — default **300**
when the default sink's `node.name` starts with `bluez_output`, else **0**.
The env value (a non-negative integer) wins; `0` disables the warm-up.

Multi-speaker voices take a `:speaker` suffix — a name from the voice's
`speaker_id_map` in its `.onnx.json` (e.g. `:F` or `:M`) or a speaker
number:

```sh
FREEFALL_TTS_VOICE_ES=es_ES-sharvard-medium:M freefall_say.py
```

The Spanish default is `es_ES-sharvard-medium:F`. An unknown speaker name
or an out-of-range number warns on stderr and falls back to speaker 0.

## Pronunciation dictionary

The Spanish voice mispronounces English words ("Freefall" sounds like
"frefal"), so before speaking, `freefall_say.py` replaces whole words
(case-insensitive, longer keys first) from a TOML dictionary for the
current language. Copy the example and edit it:

```sh
cp tools/local-tts/tts-pronunciations.example.toml ~/.config/freefall/tts-pronunciations.toml
```

The file has one table per language code (`es` / `en`, chosen with
`FREEFALL_UI_LANG`); each entry maps a word or phrase to the text
inserted verbatim — Piper inline phonemes `[[ ... ]]` (espeak-ng/IPA) or
a respelled word. Text already inside `[[ ... ]]` is never touched. A
missing file simply means no dictionary; a file that cannot be read or
parsed warns on stderr and is ignored. Point
`FREEFALL_TTS_PRONUNCIATIONS` at another path to override the default.
