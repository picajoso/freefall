"""The CLI tries instant.py before the provider: `freefall run --text` with an
instant phrase never calls the model and prints `instant: <line>`; any other
phrase still goes to the provider. Dry-run only: no real input, no desktop."""

from PIL import Image

from freefall import cli
from freefall.capture import backends, displays
from freefall.config import Config
from freefall.providers.fake import FakeProvider
from freefall.types import DisplayGeometry

DISPLAY = DisplayGeometry(1, 0, 0, 128, 96, 1.0, True)


class NoModel:
    """A provider that fails the test if it is ever called."""

    name = "fake:no-model"

    def __init__(self):
        self.calls = 0

    def stream(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("an instant command must not call the provider")


class FakeBackend:
    name = "fake"

    def grab(self, display, max_edge):
        return Image.new("RGB", (128, 96), "white")


def _patch(monkeypatch, tmp_path, provider):
    monkeypatch.setattr(displays, "list_displays", lambda: [DISPLAY])
    monkeypatch.setattr(displays, "cursor_position", lambda: (10, 10))
    monkeypatch.setattr(backends, "make_backend", lambda *a, **kw: FakeBackend())
    monkeypatch.setattr("freefall.providers.get_provider", lambda spec, cfg=None: provider)
    monkeypatch.setattr(cli, "load_config", lambda *a, **kw: Config(
        provider="openai:gpt-6-luna", decider="local", data_dir=str(tmp_path), runs_dir=str(tmp_path),
    ))


def test_cli_instant_command_never_calls_the_provider(monkeypatch, tmp_path, capsys):
    provider = NoModel()
    _patch(monkeypatch, tmp_path, provider)
    assert cli.main(["run", "--text", "nueva pestaña", "--no-tap"]) == 0
    out = capsys.readouterr().out
    assert "instant: press control+t" in out
    assert "gate: allow" in out  # ctrl+t is a safe navigation combo, no risk call
    assert provider.calls == 0
    assert "result: done" in out


def test_cli_non_instant_phrase_still_uses_the_provider(monkeypatch, tmp_path, capsys):
    provider = FakeProvider(script='done "ok"\n')
    _patch(monkeypatch, tmp_path, provider)
    assert cli.main(["run", "--text", "cuéntame un chiste corto", "--no-tap"]) == 0
    out = capsys.readouterr().out
    assert "instant:" not in out
    assert len(provider.calls) == 1
