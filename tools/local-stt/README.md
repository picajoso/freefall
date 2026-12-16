# Local speech-to-text for Freefall (Linux)

Spanish-first, offline, CPU-only (no GPU memory used):

- **Cohere Transcribe 2 Nano** gives the final transcript through an
  OpenAI-compatible `POST /v1/audio/transcriptions` on `127.0.0.1:8085`.
- **NVIDIA Nemotron 3.5 ASR Streaming** gives live partials while you speak,
  over a Unix socket (`$XDG_RUNTIME_DIR/freefall-stt.sock`).

The server starts on demand and exits after 10 minutes idle (~4 GB RAM while loaded).
`stt-corrections.example.toml` fixes names the models miss (Omarchy, Hyprland, Xataka...).
Copy it to `~/.config/freefall/stt-corrections.toml`; it is re-read on save.

On 24 spoken Spanish desktop commands it got 94% of key terms right (WER 11.7%)
in ~0.35 s on an i5-13400F, ahead of Parakeet v3, Nemotron and Whisper large-v3-turbo.

## Install

```sh
uv venv -p 3.12 ~/.local/share/freefall-stt/venv
uv pip install --python ~/.local/share/freefall-stt/venv/bin/python \
  --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
  torch "transformers[audio]>=5.27" accelerate soundfile sherpa-onnx huggingface-hub
cp freefall-stt.service ~/.config/systemd/user/   # adjust the paths inside
systemctl --user daemon-reload
# First run downloads the models: start once without HF_HUB_OFFLINE=1.
```

## Use

- Freefall: `stt = "local:cohere-transcribe-2.0-nano"` in `~/.config/freefall/config.toml`,
  then `freefall run --voice` (the mic is read with PipeWire's `pw-record`).
- Dictation in a terminal: `python3 freefall_dictate.py` prints the order on stdout
  (Enter = done, Tab = type instead, Esc = cancel). It switches a Bluetooth headset to
  its mic profile while listening and restores it after. On a cold start the precise
  model is still loading: the live text shows first and the precise one replaces it as
  soon as it lands (at most `FREEFALL_DICTATE_FINAL_MAX_S`, 25 s by default).
