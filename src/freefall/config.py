"""Typed configuration from TOML + environment + CLI overrides.

Lookup order (later wins): defaults, ~/.config/freefall/config.toml,
./freefall.toml, environment (FREEFALL_*), CLI flags. The
working-directory file may not set keys, endpoints, providers, safety
settings or storage locations (CWD_CONFIG_UNTRUSTED).

API keys are never stored in config. Config only names the environment
variable that holds each key, so `secret-run exec --use NAME` style injection
works without the key touching disk.
"""
from __future__ import annotations

import ipaddress
import os
import sys
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

# vendor -> env var names tried in order
DEFAULT_KEY_ENVS: dict[str, list[str]] = {
    "openai": ["OPENAI_API_KEY"],
    "anthropic": ["ANTHROPIC_API_KEY", "CLAUDE_API_KEY"],
    "gemini": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
    "openrouter": ["OPENROUTER_API_KEY"],
    "openai-compatible": ["OPENAI_COMPATIBLE_API_KEY"],
    "deepgram": ["DEEPGRAM_API_KEY"],
    "typesafe": ["TYPESAFE_API_KEY"],
    "dashscope": ["DASHSCOPE_API_KEY"],
    # Bearer key of a dexter-server started with DEXTER_SERVER_KEY (optional).
    "dexter": ["FREEFALL_DEXTER_KEY"],
}

DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434/v1",
    "lmstudio": "http://localhost:1234/v1",
    "vllm": "http://localhost:8000/v1",
    "openai-compatible": "http://localhost:8000/v1",
}

FREEFALL_ENVS = {
    "FREEFALL_POINTER": "pointer",
    "FREEFALL_DEXTER_URL": "dexter_url",
    "FREEFALL_POINTER_GUARD_BOX": "pointer_guard_box",
    "FREEFALL_DEXTER_ALLOW_CLEARTEXT": "dexter_allow_cleartext",
}

CWD_CONFIG = Path("freefall.toml")
CONFIG_PATHS = [
    Path.home() / ".config" / "freefall" / "config.toml",
    CWD_CONFIG,
]
# A config file in the working directory can ride along with a cloned repo.
# It may not reroute API traffic or screen frames (provider, stt,
# live_provider, grounder, exclude_bundle_ids), pick which env vars are read
# as keys (keys, key_envs), weaken the safety check (decider, risk_check,
# risk_threshold, risk_timeout_s, confirmations), choose a program to run
# (codex_bin), change what the models are asked for (planner_extra_body,
# decider_extra_body), or move where data and logs are written (data_dir,
# runs_dir, log_sessions). The user config and an explicit --config path keep
# full trust; environment variables still apply.
CWD_CONFIG_UNTRUSTED = frozenset({
    "base_urls", "keys", "key_envs", "decider", "risk_check", "risk_threshold", "risk_timeout_s",
    "pointer", "dexter_url", "dexter_allow_cleartext", "codex_bin",
    "confirmations", "exclude_bundle_ids", "provider", "stt", "live_provider", "grounder",
    "data_dir", "runs_dir", "log_sessions", "planner_extra_body", "decider_extra_body", "say_command",
})

# Request-body keys the OpenAI-compatible adapter sets itself; extra_body
# tables may not override them (config error, like the other validations).
RESERVED_BODY_KEYS = frozenset({"model", "messages", "stream", "max_tokens", "stream_options"})


def _is_loopback(host: str | None) -> bool:
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False  # any other name may resolve off this Mac


def check_base_url(vendor: str, url: str) -> None:
    """Raise ValueError for a provider URL that would leak keys or screenshots.

    Keys and frames go to this URL. Credentials in the URL end up in logs, and
    cleartext http to another host sends both over the network unencrypted.
    The error never echoes the URL, which may hold a credential.
    """
    try:
        parts = urlsplit(url)
        host = parts.hostname
        _ = parts.port  # raises on a malformed port
    except ValueError:
        raise ValueError(f"base URL for {vendor!r} is not a valid URL") from None
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise ValueError(f"base URL for {vendor!r} must not contain credentials")
    if parts.scheme not in ("http", "https") or not host:
        raise ValueError(f"base URL for {vendor!r} must be an http:// or https:// URL")
    if parts.scheme == "http" and not _is_loopback(host) and os.environ.get("FREEFALL_ALLOW_CLEARTEXT_BASE_URL") != "1":
        raise ValueError(
            f"base URL for {vendor!r} uses cleartext http:// to {host!r}, which would send keys and screenshots "
            "unencrypted; use https://, an SSH tunnel to a local port, or set FREEFALL_ALLOW_CLEARTEXT_BASE_URL=1"
        )


@dataclass
class Config:
    provider: str = "openrouter:google/gemini-3.1-flash-lite"
    decider: str = "openai:gpt-6-luna"
    dry_run: bool = True

    # capture
    max_edge: int = 1280
    fps: float = 4.0
    jpeg_quality: int = 70
    change_threshold: float = 1.5  # mean abs diff (0..255) on a small gray thumbnail
    heartbeat_s: float = 2.0  # keep a frame at least this often even if unchanged
    ring_size: int = 8
    display: int = 0  # 0 = display under the cursor, else CGDirectDisplayID index (1-based)
    exclude_bundle_ids: list[str] = field(default_factory=list)

    # brain
    max_turns: int = 6
    max_seconds: float = 120.0
    # A whole planner turn gets at most this long (BrainConfig.turn_timeout_s):
    # a legitimate slow turn measured ~30-40 s on the local model, so 90 s
    # caps a hung provider call without killing slow-but-alive turns; the
    # bench and dry_run use instant fakes and are unaffected.
    turn_timeout_s: float = 90.0
    max_tokens: int = 600
    frames_per_turn: int = 1
    app_response_timeout_s: float = 1.5
    coordinate_space: str = "auto"  # how the planner writes X Y: auto (per provider) | pixels | norm1000
    # Extra keys merged into the chat-completions request body of the
    # OpenAI-compatible providers (ollama, lmstudio, vllm, openrouter, ...),
    # one table per role: the planner may keep the model's reasoning while
    # the decider turns it off, e.g. [decider_extra_body.chat_template_kwargs]
    # enable_thinking = false. The keys the adapter sets itself are refused.
    planner_extra_body: dict = field(default_factory=dict)
    decider_extra_body: dict = field(default_factory=dict)
    # Fast mode (BrainConfig.fast_mode): the planner answers without reasoning
    # (3-15x faster but weaker) and the turn after a problem signal of the
    # previous turn thinks with planner_extra_body as-is. Innocuous enough to
    # be set from ./freefall.toml (not in CWD_CONFIG_UNTRUSTED); the fast
    # request body itself is an internal BrainConfig constant, never a config
    # key, so fast mode opens no new body channel.
    fast_mode: bool = False

    # safety
    risk_threshold: float = 0.6  # normalized 0..1; at or above needs confirmation
    risk_timeout_s: float = 2.5
    risk_check: str = "mutating"  # "mutating" | "off"
    # Ask before irreversible, high-risk actions (send, delete, pay,
    # credentials). False: never ask; deny rules still apply. A client can
    # turn it off per session (session.create `confirmations: false`).
    confirmations: bool = True

    # pointer lane: the planner writes `point "Click the Apply button"` and a
    # pointer model does the mouse work. Off unless set. FREEFALL_POINTER and
    # FREEFALL_DEXTER_URL set these from the environment.
    pointer: str = ""  # "" | "dexter" | "dexter:ws://host:port/ws"
    dexter_url: str = ""
    pointer_max_seconds: float = 20.0
    # When the screen does not show the effect, Dexter presses again. Cap it.
    pointer_max_presses: int = 2
    # "x0,y0,x1,y1" in frame pixels (with a target app the frame is the app
    # crop, so these are crop-relative): refuse any frame lit outside this box
    # (privacy.check). For benches and tests against one fixture app.
    pointer_guard_box: str = ""
    # ws:// to a host that is not this Mac is refused unless this is set.
    dexter_allow_cleartext: bool = False

    # voice
    stt: str = "openai:gpt-4o-mini-transcribe"
    partial_every_s: float = 1.0
    # Hands-free mode (freefall listen): the language sent to the STT server
    # and exported as FREEFALL_UI_LANG for the TTS voice. "" = "es".
    listen_lang: str = ""
    # Hands-free mode (freefall listen): start orders from partial transcripts
    # (the agent may act while the user is still speaking). False (default):
    # wait for the FINAL utterance — the order starts once the request is
    # complete. The listen CLI flag --early-intent turns this on per session.
    listen_early_intent: bool = False
    # Hands-free mode (freefall listen): the mid-stream stale-plan watch
    # (BrainConfig.replan_watch). False (default): in a listen session the
    # user never touches mouse or keyboard, so the screen moves on the
    # agent's own account far more often than the plan goes stale.
    listen_replan_watch: bool = False
    # Hands-free mode (freefall listen): sentence continuation — a final is
    # NOT dispatched immediately; consecutive finals separated by less than
    # this many seconds are merged into ONE utterance (joined with a space)
    # before any handling. The 7th real session split one order in two at a
    # short pause ("Quiero que cierres la pestaña." + "De YouTube, ...") and
    # the second half was consumed as the answer to a confirmation. 0
    # disables the merge (every final is dispatched as it arrives).
    listen_merge_s: float = 1.2
    # Hands-free mode (freefall listen): the desktop confirmation dialog
    # racing the voice question. False (default): the dialog is OFF — a
    # hands-free session asks BY VOICE only (the user does not want popups
    # while the agent works). The listen CLI flag --confirm-dialog turns it
    # back on per session. `run` is unaffected: it keeps its own dialogs.
    listen_confirm_dialog: bool = False
    # Hands-free mode (freefall listen): the half-duplex policy — whether the
    # microphone is dropped while Freefall speaks (so its own voice is never
    # transcribed as an order). "auto" (default): OFF when the default
    # PipeWire sink is a headset/headphones (the user wears them; with
    # headphones there is no echo, the mic can stay open and an answer heard
    # while the question is still being spoken counts), ON elsewhere; a sink
    # that cannot be read keeps it ON (the safe default). "on"/"off" force
    # the policy. The listen CLI flag --half-duplex overrides it per session.
    listen_half_duplex: str = "auto"
    # Hands-free mode (freefall listen): how long the voice answer to a
    # confirmation gets AFTER the question finished playing (the answer slot
    # itself opens at confirm_asked — an answer heard while the question is
    # still being spoken counts). The hard cap from confirm_asked lives in
    # listen_confirm (CONFIRM_MAX_TOTAL_S).
    listen_answer_timeout_s: float = 30.0

    # live mode (README: Live mode)
    live_provider: str = "gemini-live:gemini-4-live"
    grounder: str = "gemini-computer-use:gemini-3.5-flash-lite"  # "" = AX only
    live_silence_ms: int = 300  # end-of-speech silence before the live model answers

    # ChatGPT plan (provider "chatgpt:"): runs the user's own Codex CLI. Off
    # unless that provider is picked. "" = find a trusted `codex` in the usual
    # install folders, then absolute PATH folders; else an absolute path. Never
    # installed or downloaded by Freefall, and never set by ./freefall.toml.
    codex_bin: str = ""
    codex_effort: str = "low"  # reasoning effort per planner turn; "" = the model's default

    # After a turn that changed something, a step_done question may end the
    # run before the planner speaks again when P(done) >= this. 0 turns it
    # off: only the planner's own `done` ends a run (a weak judge model can
    # call a half-done task complete).
    early_done: float = 0.8

    # A command that speaks each `say` line: the text goes to its stdin, one
    # run per line, in order (e.g. tools/local-tts/freefall_say.py with Piper).
    # "" = say lines are only printed. Never set by ./freefall.toml.
    say_command: str = ""

    # storage
    runs_dir: str = "runs"
    log_sessions: bool = False  # serve: write one JSONL timing log per app session to runs_dir
    data_dir: str = str(Path.home() / ".freefall")

    key_envs: dict[str, list[str]] = field(default_factory=lambda: {k: list(v) for k, v in DEFAULT_KEY_ENVS.items()})
    base_urls: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_BASE_URLS))

    # ---- secrets (never stored, read from env at call time) ----
    def api_key(self, vendor: str) -> str | None:
        for name in self.key_envs.get(vendor, []):
            value = os.environ.get(name)
            if value:
                return value
        return None

    def api_key_source(self, vendor: str) -> str | None:
        """Name of the env var that supplies the key (never the value)."""
        for name in self.key_envs.get(vendor, []):
            if os.environ.get(name):
                return name
        return None

    def base_url(self, vendor: str) -> str:
        env = os.environ.get(f"FREEFALL_{vendor.upper().replace('-', '_')}_BASE_URL")
        url = (env or self.base_urls.get(vendor) or "").rstrip("/")
        if url:
            check_base_url(vendor, url)
        return url

    def set_key_env(self, vendor: str, env_name: str) -> None:
        from .redact import remember_env

        remember_env(env_name)  # its value is scrubbed from provider errors
        envs = self.key_envs.setdefault(vendor, [])
        if env_name in envs:
            envs.remove(env_name)
        envs.insert(0, env_name)

    def public_dict(self) -> dict[str, Any]:
        """Config for logs. Contains env var names only, never values."""
        return {f.name: getattr(self, f.name) for f in fields(self)}


def _checked(key: str, current: Any, value: Any) -> Any:
    """Validate one TOML value against the field it sets.

    tomllib keeps strings, numbers and booleans apart, so without this a
    quoted number is stored as a str and only crashes where it is used
    (range(max_turns + 1), deque(maxlen=...), asyncio.timeout(...),
    risk >= threshold). Ints are allowed for float fields: TOML users write
    fps = 4, not 4.0.
    """
    if isinstance(current, bool):
        expected, ok = "a boolean", isinstance(value, bool)
    elif isinstance(current, int):
        expected, ok = "an integer", isinstance(value, int) and not isinstance(value, bool)
    elif isinstance(current, float):
        expected, ok = "a number", isinstance(value, (int, float)) and not isinstance(value, bool)
        if ok:
            value = float(value)
    elif isinstance(current, str):
        expected, ok = "a string", isinstance(value, str)
    elif isinstance(current, list):
        expected, ok = (
            "a list of strings",
            isinstance(value, list) and all(isinstance(item, str) for item in value),
        )
    elif isinstance(current, dict):
        expected, ok = "a table", isinstance(value, dict)
        if ok and key in ("planner_extra_body", "decider_extra_body"):
            clash = RESERVED_BODY_KEYS & value.keys()
            if clash:
                raise ValueError(
                    f"config {key!r} cannot set {', '.join(sorted(clash))}: the adapter sets "
                    "those request-body keys itself"
                )
    else:
        return value
    if not ok:
        raise ValueError(f"config {key!r} must be {expected}, got {value!r}")
    return value


def _apply(cfg: Config, data: dict[str, Any]) -> None:
    names = {f.name for f in fields(cfg)}
    for key, value in data.items():
        key = key.replace("-", "_")
        if key == "keys" and isinstance(value, dict):
            for vendor, env_name in value.items():
                cfg.set_key_env(vendor, str(env_name))
        elif key == "base_urls" and isinstance(value, dict):
            cfg.base_urls.update({k: str(v) for k, v in value.items()})
        elif key in names:
            setattr(cfg, key, _checked(key, getattr(cfg, key), value))


def _coerce(current: Any, raw: str) -> Any:
    if isinstance(current, bool):
        return raw.lower() in {"1", "true", "yes", "on"}
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, list):
        return [p for p in raw.split(",") if p]
    return raw


class ConfigError(ValueError):
    """A config file could not be opened or parsed."""


def _untrusted(data: dict[str, Any]) -> dict[str, Any]:
    """Drop keys a working-directory config may not set, and say which."""
    dropped = [k for k in data if str(k).replace("-", "_") in CWD_CONFIG_UNTRUSTED]
    if dropped:
        print(f"warning: ignoring {', '.join(dropped)} from ./freefall.toml (a working-directory "
              "config may not change keys, endpoints or safety checks; use the user config or --config)",
              file=sys.stderr, flush=True)
    return {k: v for k, v in data.items() if k not in dropped}


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    cfg = Config()
    paths = [Path(path).expanduser()] if path is not None else CONFIG_PATHS
    for p in paths:
        if path is None and not p.is_file():
            continue
        try:
            with p.open("rb") as fh:
                data = tomllib.load(fh)
            if path is None and p == CWD_CONFIG:
                data = _untrusted(data)
            _apply(cfg, data)
        except (OSError, ValueError) as exc:
            detail = exc.strerror if isinstance(exc, OSError) else str(exc)
            raise ConfigError(f"cannot read config {p}: {detail}") from exc
    for f in fields(cfg):
        raw = os.environ.get(f"FREEFALL_{f.name.upper()}")
        if raw is not None and not isinstance(getattr(cfg, f.name), dict):
            setattr(cfg, f.name, _coerce(getattr(cfg, f.name), raw))
    for env, name in FREEFALL_ENVS.items():
        if os.environ.get(env):
            setattr(cfg, name, _coerce(getattr(cfg, name), os.environ[env]))
    if overrides:
        _apply(cfg, {k: v for k, v in overrides.items() if v is not None})
    return cfg


def split_spec(spec: str) -> tuple[str, str]:
    """"openrouter:google/gemini-2.5-flash" -> ("openrouter", "google/gemini-2.5-flash")."""
    vendor, sep, rest = spec.partition(":")
    if not sep:
        return vendor.strip().lower(), ""
    return vendor.strip().lower(), rest.strip()
