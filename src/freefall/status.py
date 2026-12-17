"""The shared status file: what Freefall is doing right now, for other
local programs on the same machine.

Contract (a shared agreement: `freefall listen` writes it, readers such as
the overlay consume it):

  Path      $XDG_RUNTIME_DIR/freefall/status.json (the directory is 0700).
  Write     atomic: write status.json.tmp then os.replace, so a reader
            never sees half a file.
  Content   UTF-8 JSON object, at most 2 KB, every string truncated to 200
            characters:

              {"v": 1, "ts": 1797400000.12, "pid": 12345,
               "phase": "idle|listening|hearing|thinking|acting|speaking|confirming|stopped",
               "lang": "es", "partial": "texto que va oyendo", "task": "orden actual o vacía",
               "action": "última línea ejecutada, p.ej. click 950 57", "say": "última frase dicha",
               "result": "done|failed|stopped|unverified|" }

  Target  OPTIONAL field (schema v stays 1; readers ignore it when absent):
          the window a confirmation acts on, in Hyprland GLOBAL layout
          coordinates (exactly `at`/`size` of `hyprctl clients -j`: logical
          pixels, multi-monitor offsets included), as
          {"x": .., "y": .., "w": .., "h": .., "label": "short window name"}.
          Present while phase is "confirming" (and while "acting" on it, if
          the writer wants a short highlight); key absent or null as soon as
          the question is answered or the action ends. `label` is <= 60 chars
          of untrusted app text: render it as plain text.

  Prompt  OPTIONAL field (schema v stays 1; readers ignore it when absent):
          what the bar asks the user to say while a confirmation question is
          open — "sí / no" (or "sí / no / sí a todas" when the bulk answer
          applies; EN "yes / no"). A plain string of at most PROMPT_MAX (40)
          characters of untrusted text: render it as plain text. Key absent
          or null as soon as the answer is heard (or the question ends).

  Hint    OPTIONAL field (schema v stays 1; readers ignore it when absent):
          what the bar shows AFTER words that missed the wake word — the
          heard text (in `partial`, phase "listening") plus a hint in the
          session's language ("empieza con «Freefall»"; EN "start with
          «Freefall»"). A plain string of at most HINT_MAX (40) characters
          of untrusted text: render it as plain text. The writer clears it
          about HINT_S (4) seconds after the miss.

  Freshness a reader treats the file as STALE (Freefall not running) when
            `ts` is older than 30 s while phase is not idle/listening,
            older than 120 s otherwise, or the file is missing or
            unparseable. Writers refresh `ts` at least every 10 s while
            running (a heartbeat) and write phase "stopped" on clean exit.

Every string field carries untrusted text (it comes from speech and from
the model), so readers must render them as plain text, never as markup.
"""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from pathlib import Path

VERSION = 1
PHASES = ("idle", "listening", "hearing", "thinking", "acting", "speaking", "confirming", "stopped")
MAX_STR = 200  # characters per string field
MAX_BYTES = 2048  # the whole file
HEARTBEAT_S = 10.0  # ts is refreshed at least this often while running
# Documented for readers (is_stale): the age limits of the contract.
STALE_ACTIVE_S = 30.0
STALE_IDLE_S = 120.0
# The untrusted free-text fields of the contract.
TEXT_FIELDS = ("partial", "task", "action", "say", "result")
# The optional window-target highlight: {"x","y","w","h"} ints + "label"
# (<= TARGET_LABEL chars of untrusted text), or None (key absent from the
# document — the contract lets readers ignore it when it is not there).
TARGET_LABEL = 60
# The optional answer prompt: what the bar asks the user to say while a
# confirmation question is open ("sí / no"), <= PROMPT_MAX chars of untrusted
# text, or None (key absent — the contract lets readers ignore it when it is
# not there, and the writer drops it as soon as the answer is heard).
PROMPT_MAX = 40
# The optional wake hint: what the bar shows after words that missed the
# wake word ("empieza con «Freefall»"), <= HINT_MAX chars of untrusted text,
# or None (key absent). The writer clears it about HINT_S seconds after the
# miss — long enough to read, short enough not to stick around.
HINT_MAX = 40
HINT_S = 4.0


def clean_target(value) -> dict | None:
    """The `target` field as the contract fixes it: ints x/y/w/h and a short
    label string, or None (absent) when the value is not one. Untrusted label
    truncated; anything malformed drops to None rather than poison the file."""
    if value is None:
        return None
    if not isinstance(value, dict):
        return None
    try:
        x, y = int(value["x"]), int(value["y"])
        w, h = int(value["w"]), int(value["h"])
    except (KeyError, TypeError, ValueError):
        return None
    label = value.get("label")
    label = "" if label is None else str(label)[:TARGET_LABEL]
    return {"x": x, "y": y, "w": w, "h": h, "label": label}


def clean_prompt(value) -> str | None:
    """The `prompt` field as the contract fixes it: a short string (at most
    PROMPT_MAX characters), or None (key absent) for None/empty/malformed
    values — a broken prompt never poisons the file."""
    if value is None:
        return None
    text = value if isinstance(value, str) else str(value)
    text = text.strip()
    return text[:PROMPT_MAX] if text else None


def clean_hint(value) -> str | None:
    """The `hint` field as the contract fixes it: a short string (at most
    HINT_MAX characters), or None (key absent) for None/empty/malformed
    values — a broken hint never poisons the file."""
    if value is None:
        return None
    text = value if isinstance(value, str) else str(value)
    text = text.strip()
    return text[:HINT_MAX] if text else None


# A Brain run status in the status file's result vocabulary. Anything else
# (max_turns, timeout, ...) reads as "" — the contract lists four words.
RESULT_WORDS = {"done": "done", "error": "failed", "stopped": "stopped", "unverified": "unverified"}


def result_word(run_status: str) -> str:
    """The status file's `result` field for a Brain run status."""
    return RESULT_WORDS.get(run_status, "")


def default_path() -> Path:
    """$XDG_RUNTIME_DIR/freefall/status.json, with a temp-dir fallback for
    environments where the runtime dir is not set (a service, CI)."""
    base = os.environ.get("XDG_RUNTIME_DIR", "")
    if base:
        return Path(base) / "freefall" / "status.json"
    root = Path(tempfile.gettempdir())
    if hasattr(os, "getuid"):
        root = root / f"freefall-{os.getuid()}"
    else:  # pragma: no cover - Windows has no getuid
        root = root / "freefall"
    return root / "status.json"


class StatusFeed:
    """Writes the status file: update(**fields) merges and rewrites it, a
    heartbeat task keeps `ts` fresh while the session runs, and close()
    writes phase "stopped" for a clean exit. A broken status file never
    stops Freefall: every write failure is swallowed."""

    def __init__(self, path: str | Path | None = None, *, heartbeat_s: float = HEARTBEAT_S,
                 lang: str = "es", hint_s: float = HINT_S):
        self.path = Path(path) if path is not None else default_path()
        self.lang = (lang or "es").strip().lower()[:2] or "es"
        self.heartbeat_s = heartbeat_s
        self.hint_s = hint_s
        self._fields: dict = {"phase": "idle", "lang": self.lang, "partial": "", "task": "",
                              "action": "", "say": "", "result": "", "target": None,
                              "prompt": None, "hint": None}
        self._hb: asyncio.Task | None = None
        self._hint_task: asyncio.Task | None = None
        self._hint_partial: str = ""
        self._closed = False

    # ---------------------------------------------------------------- writing
    def update(self, **fields) -> None:
        """Merge `fields` into the status (unknown keys ignored) and write
        the file. After close() updates are dropped: the session ended."""
        if self._closed:
            return
        self._merge(fields)
        self._write()

    def apply(self, phase: str, fields: dict) -> None:
        """The Brain.on_status hook shape: `phase` "" keeps the current
        phase and `fields` is merged; one write."""
        if self._closed:
            return
        merged = dict(fields)
        if phase:
            merged["phase"] = phase
        self._merge(merged)
        self._write()

    def _merge(self, fields: dict) -> None:
        hint_set = False
        for key, value in fields.items():
            if key in self._fields:
                if key == "target":
                    # The contract fixes the shape: a window rectangle + short
                    # label, or None (the key then leaves the document).
                    value = clean_target(value)
                elif key == "prompt":
                    # The contract fixes the shape: a short string, or None
                    # (the key then leaves the document).
                    value = clean_prompt(value)
                elif key == "hint":
                    # The contract fixes the shape: a short string, or None
                    # (the key then leaves the document). A hint that was set
                    # schedules its own removal ~hint_s later.
                    value = clean_hint(value)
                    hint_set = value is not None
                self._fields[key] = value
        # The contract fixes the types: every text field is a string.
        for key in TEXT_FIELDS:
            value = self._fields[key]
            if not isinstance(value, str):
                self._fields[key] = "" if value is None else str(value)
        if hint_set:
            # Remember the partial the hint arrived with: the miss's words
            # live ~hint_s seconds too, and the clear task only removes the
            # partial while it is still that exact text (a newer partial from
            # the microphone owns itself).
            self._hint_partial = self._fields.get("partial", "")
            self._schedule_hint_clear()

    def _schedule_hint_clear(self) -> None:
        """The hint lives ~hint_s seconds: a task rewrites the file without
        it (the 6th real session's wake-miss hint is read once, not forever).
        Without a running loop — a writer outside a session — the hint waits
        for the next write or the close: the honest degradation, since only
        the writer knows when the moment has passed."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._hint_task is not None:
            self._hint_task.cancel()
        self._hint_task = loop.create_task(self._clear_hint())

    async def _clear_hint(self) -> None:
        try:
            await asyncio.sleep(self.hint_s)
        except asyncio.CancelledError:
            return
        if self._closed:
            return
        self._fields["hint"] = None
        # The miss's words expire with the hint — unless the microphone has
        # since written a newer partial, which owns itself.
        if self._fields.get("partial", "") == self._hint_partial:
            self._fields["partial"] = ""
        self._write()

    def _encode(self) -> bytes:
        """The document as UTF-8 JSON within the 2 KB cap. Every string is
        truncated to MAX_STR; if the whole document still does not fit, the
        string budgets shrink (the phase and lang stay)."""
        for budget in (MAX_STR, 100, 40, 12):
            doc = {"v": VERSION, "ts": time.time(), "pid": os.getpid()}
            for key, value in self._fields.items():
                if key in ("target", "prompt", "hint"):
                    continue  # added below, only while they are set
                doc[key] = value[:budget] if isinstance(value, str) else value
            target = self._fields.get("target")
            if target is not None:
                doc["target"] = target
            prompt = self._fields.get("prompt")
            if prompt is not None:
                doc["prompt"] = prompt  # already bounded to PROMPT_MAX by clean_prompt
            hint = self._fields.get("hint")
            if hint is not None:
                doc["hint"] = hint  # already bounded to HINT_MAX by clean_hint
            data = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            if len(data) <= MAX_BYTES:
                return data
        # Pathological inputs (many multi-byte characters): drop the untrusted
        # free text entirely rather than exceed the cap.
        doc = {"v": VERSION, "ts": time.time(), "pid": os.getpid(),
               "phase": self._fields["phase"][:MAX_STR], "lang": self._fields["lang"][:MAX_STR],
               "partial": "", "task": "", "action": "", "say": "", "result": ""}
        return json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    def _write(self) -> None:
        data = self._encode()
        parent = self.path.parent
        tmp = parent / (self.path.name + ".tmp")
        try:
            # Owner-only like the brain's control socket: the status holds
            # untrusted speech text and the current task.
            parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(parent, 0o700)  # mkdir's mode is masked by the umask
            tmp.write_bytes(data)
            os.replace(tmp, self.path)
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    # -------------------------------------------------------------- lifecycle
    def start(self) -> None:
        """Write the initial status and start the heartbeat task (needs a
        running event loop)."""
        self.update(phase="listening")
        if self.heartbeat_s > 0 and not self._closed and self._hb is None:
            self._hb = asyncio.create_task(self._heartbeat())

    async def _heartbeat(self) -> None:
        while True:
            await asyncio.sleep(self.heartbeat_s)
            self._write()  # same fields, fresh ts

    def close(self) -> None:
        """Clean exit: write phase "stopped" and stop the heartbeat."""
        if self._closed:
            return
        self._closed = True
        self._fields["phase"] = "stopped"
        self._write()
        if self._hb is not None:
            self._hb.cancel()
            self._hb = None
        if self._hint_task is not None:
            self._hint_task.cancel()
            self._hint_task = None


# ------------------------------------------------------------------- readers
def read_status(path: str | Path | None = None) -> dict | None:
    """The status document, or None when missing/unparseable (a reader
    treats that as "Freefall not running")."""
    p = Path(path) if path is not None else default_path()
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def is_stale(doc: dict | None, now: float | None = None) -> bool:
    """The contract's freshness rule: STALE when the file is missing or
    unparseable, `ts` is older than 30 s while the phase is not
    idle/listening, or older than 120 s otherwise."""
    if not doc:
        return True
    ts = doc.get("ts")
    if not isinstance(ts, (int, float)):
        return True
    now = time.time() if now is None else now
    phase = doc.get("phase")
    limit = STALE_IDLE_S if phase in ("idle", "listening") else STALE_ACTIVE_S
    return now - ts > limit