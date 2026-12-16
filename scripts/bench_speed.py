"""DRY-RUN speed benchmark of the real planning path: CLI-equivalent Brain,
real provider, fixed synthetic images. Never live, never touches the desktop.

    # generate the fixed images once (scripts/make_bench_images.py), then:
    .venv/bin/python scripts/bench_speed.py                       # 3 reps per task
    .venv/bin/python scripts/bench_speed.py --reps 5 --label base
    .venv/bin/python scripts/bench_speed.py --extra-body '{"reasoning_effort": "low"}' --label low
    .venv/bin/python scripts/bench_report.py bench/results/speed-base.json \
        bench/results/speed-low.json

Each run feeds ONE task's fixed image through the real Brain in DRY-RUN mode
(no capture backend, no input monitor, no window focus reads, DryRunBackend
records instead of posting): the same prompt builder, safety gate, line
parser, dispatcher and provider adapter the `freefall run` path uses. The
screen never changes between turns, which is the point: every number is a
property of the model and the pipeline under a constant input, so runs are
repeatable and comparable across reasoning settings.

Per task and repetition the run file records (milliseconds unless noted):

  total_ms          wall time of brain.run(), task start to final state
  first_command_ms  run start to the first command dispatched (safety gate
                    included); the closest bench analogue of "time to first
                    action" the user feels
  turns_detail[]    per planner turn: ttft_ms (request -> first token),
                    transport_ms (request -> headers), inference_ms (headers
                    -> first token), generation_ms (request -> stream end),
                    input_tokens, output_tokens, finish_reason
  commands_detail[] per command line, with the brain's own six clocks

Model endpoint: --base-url (default the local ninfer at
http://127.0.0.1:8084/v1) and --model; without --model the first id from
GET {base-url}/models is used. The API key, if the server needs one, comes
from OPENAI_COMPATIBLE_API_KEY (never stored, never printed).
--extra-body merges extra keys into every planner request body (e.g.
{"reasoning_effort": "low"} to compare low/medium/high/none effort levels);
keys the adapter sets itself cannot be overridden.

--provider fake runs the whole bench offline against the scripted provider
(no network, no model): useful for checking the harness and the task files.

Task files (TOML or JSON) list tasks with the image each one plans against;
image paths are relative to the task file:

    [[task]]
    name = "abrir-gestor-descargas"
    text = "Abre el gestor de archivos y navega a la carpeta Descargas."
    image = "images/escritorio.png"
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# This worktree's code wins over the editable install in the shared venv
# (same trick the repo-root conftest.py uses for pytest).
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import httpx  # noqa: E402

DEFAULT_BASE_URL = "http://127.0.0.1:8084/v1"  # the local ninfer server
KEY_ENV = "OPENAI_COMPATIBLE_API_KEY"


class BenchError(RuntimeError):
    pass


@dataclass
class BenchTask:
    name: str
    text: str
    image: Path


# --------------------------------------------------------------------- inputs
def load_tasks(path: Path, images_dir: Path | None = None) -> list[BenchTask]:
    """Parse a task file (TOML [[task]] tables or JSON {"tasks": [...]}).

    `image` resolves against the task file's directory, or against
    `images_dir` by file name when given, so one image folder can serve
    several task files."""
    path = Path(path)
    if path.suffix == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise BenchError(f"cannot read task file {path}: {exc}") from exc
        raw = data.get("tasks", data) if isinstance(data, dict) else data
    else:
        import tomllib

        try:
            with path.open("rb") as fh:
                data = tomllib.load(fh)
        except (OSError, ValueError) as exc:
            raise BenchError(f"cannot read task file {path}: {exc}") from exc
        raw = data.get("task") or data.get("tasks") or []
    if not isinstance(raw, list) or not raw:
        raise BenchError(f"{path}: no tasks found (expected a list of tasks)")
    tasks: list[BenchTask] = []
    seen: set[str] = set()
    for i, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise BenchError(f"{path}: task #{i + 1} is not a table/object")
        name = str(entry.get("name") or f"task-{i + 1}")
        text = str(entry.get("text") or "").strip()
        image = entry.get("image")
        if not text:
            raise BenchError(f"{path}: task {name!r} has no 'text'")
        if not image:
            raise BenchError(f"{path}: task {name!r} has no 'image'")
        if name in seen:
            raise BenchError(f"{path}: duplicate task name {name!r}")
        seen.add(name)
        img = Path(image)
        if images_dir is not None:
            img = Path(images_dir) / img.name
        elif not img.is_absolute():
            img = path.parent / img
        tasks.append(BenchTask(name=name, text=text, image=img))
    return tasks


def make_frame(image_path: Path, clock_t: float, max_edge: int, jpeg_quality: int):
    """One synthetic image as the Frame the capture pipeline would deliver:
    downscaled to max_edge and JPEG-encoded at the same quality, so the
    planner sees exactly what a real screen would cost it."""
    from freefall.capture.gate import downscale, encode_jpeg, fit_size
    from freefall.types import DisplayGeometry, Frame
    from PIL import Image

    try:
        img = Image.open(image_path)
        img.load()
    except (OSError, ValueError) as exc:
        raise BenchError(f"cannot open image {image_path}: {exc}") from exc
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = downscale(img, max_edge)
    width, height = img.size
    assert (width, height) == fit_size(width, height, max_edge)
    frame = Frame(
        jpeg=encode_jpeg(img, jpeg_quality),
        width=width,
        height=height,
        t=clock_t,
        seq=1,
        display=DisplayGeometry(display_id=1, x=0.0, y=0.0, width_pt=float(width), height_pt=float(height),
                                scale=1.0, is_main=True),
        label=f"bench image {image_path.name}",
    )
    return frame


# ------------------------------------------------------------------- provider
class TimingCapture:
    """Wraps a provider and snapshots the StreamTiming of every stream() call.

    The brain reads provider.timing itself after each stream, but the next
    stream() replaces it; the bench keeps one copy per planner turn so the
    run file can report ttft, transport, inference and tokens per turn."""

    def __init__(self, provider):
        self._p = provider
        self.turns: list[dict] = []
        self._seen = None

    def __getattr__(self, name):
        return getattr(self._p, name)

    async def stream(self, messages, **kwargs):
        gen = self._p.stream(messages, **kwargs)
        try:
            async for chunk in gen:
                yield chunk
        finally:
            timing = getattr(self._p, "timing", None)
            if timing is not None and timing is not self._seen:
                self._seen = timing
                self.turns.append(snapshot(timing))


def snapshot(timing) -> dict:
    def ms(a, b):
        return None if a is None or b is None else round((b - a) * 1000.0, 1)

    headers = timing.headers_at if timing.headers_at is not None else timing.request_start
    return {
        "ttft_ms": ms(timing.request_start, timing.first_token_at),
        "transport_ms": ms(timing.request_start, timing.headers_at),
        "inference_ms": ms(headers, timing.first_token_at),
        "generation_ms": ms(timing.request_start, timing.done_at),
        "input_tokens": timing.input_tokens,
        "output_tokens": timing.output_tokens,
        "finish_reason": timing.finish_reason,
    }


def detect_model(base_url: str) -> str:
    """The first model id the OpenAI-compatible server lists (ninfer serves
    exactly one); avoids typing the model name for the common local case.

    Same key handling as the provider below: the listing must carry the
    bearer token when OPENAI_COMPATIBLE_API_KEY is set, because ninfer
    answers 401 to an unauthenticated GET /models."""
    url = f"{base_url.rstrip('/')}/models"
    key = os.environ.get(KEY_ENV)
    # Never log or embed the key anywhere else; None keeps the request bare.
    headers = {"authorization": f"Bearer {key}"} if key else None
    try:
        resp = httpx.get(url, timeout=5.0, headers=headers)
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise BenchError(f"cannot list models at {url}: {exc}") from exc
    try:
        data = resp.json().get("data") or []
    except ValueError:
        raise BenchError(f"{url} did not return JSON") from None
    model = next((str(item.get("id") or item.get("name")) for item in data if isinstance(item, dict)), "")
    if not model:
        raise BenchError(f"{url} lists no models; pass --model")
    return model


def make_provider(args):
    """The provider under test, wrapped so per-turn timings are kept."""
    from freefall.providers.fake import FakeProvider
    from freefall.providers.openai_compatible import OpenAICompatibleProvider

    extra_body = parse_extra_body(args.extra_body)
    if extra_body and set(extra_body) & RESERVED:
        raise BenchError(f"--extra-body may not set adapter keys: {sorted(set(extra_body) & RESERVED)}")
    if args.provider == "fake":
        script = None
        if args.fake_script:
            script = Path(args.fake_script).read_text(encoding="utf-8")
        provider = FakeProvider(
            model="bench",
            script=script,
            chunk=7,
            delay_s=(args.fake_chunk_ms or 0) / 1000,
            first_token_s=(args.fake_ttft_ms or 0) / 1000,
        )
    else:
        model = args.model or detect_model(args.base_url)
        key = os.environ.get(KEY_ENV) or None
        provider = OpenAICompatibleProvider(model, key, args.base_url.rstrip("/"))
    return TimingCapture(provider)


# Same keys freefall.config.RESERVED_BODY_KEYS protects in config files: the
# adapter sets them itself and --extra-body may not override them. Kept here
# literal so the bench checks before importing the package.
RESERVED = frozenset({"model", "messages", "stream", "max_tokens", "stream_options"})


def parse_extra_body(raw: str) -> dict:
    if not raw or raw == "{}":
        return {}
    try:
        value = json.loads(raw)
    except ValueError as exc:
        raise BenchError(f"--extra-body is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise BenchError("--extra-body must be a JSON object")
    return value


# ------------------------------------------------------------------ one bench run
async def run_one(task: BenchTask, capture: TimingCapture, args) -> dict:
    """One DRY-RUN Brain run of one task against one fixed image."""
    from freefall.act.backend import make_input_backend
    from freefall.act.executor import Executor
    from freefall.brain import Brain, BrainConfig, Printer
    from freefall.capture.ring import FrameRing
    from freefall.clock import SessionClock
    from freefall.decide.local import LocalDecider
    from freefall.providers._http import aclose_all
    from freefall.safety import KillSwitch, SafetyGate

    clock = SessionClock()  # fresh per rep: the brain's marks are this run's t=0
    ring = FrameRing()
    frame = make_frame(task.image, clock.now(), args.max_edge, args.jpeg_quality)
    ring.push(frame)
    killswitch = KillSwitch()
    backend = make_input_backend(False)  # DryRunBackend: records events, injects nothing
    executor = Executor(backend, clock, killswitch, live=False)
    gate = SafetyGate(LocalDecider(), live=False, confirmations=True)
    printer = Printer(clock) if args.verbose else Printer(clock, out=_silent_out())
    brain = Brain(
        provider=capture,
        decider=LocalDecider(),
        ring=ring,
        executor=executor,
        gate=gate,
        clock=clock,
        config=BrainConfig(
            max_turns=args.max_turns,
            max_seconds=args.max_seconds,
            max_tokens=args.max_tokens,
            dry_run=True,  # hard-wired: the bench never injects input
            show_events=args.verbose,
            planner_extra_body=parse_extra_body(args.extra_body),
        ),
        printer=printer,
    )
    brain.ask_text = None  # nobody is there to answer an ask in a bench

    # capture.turns accumulates for the whole bench (one TimingCapture serves
    # every task x rep) and the run doc is serialized only after all records
    # exist, so storing a live reference here would write the whole run's
    # turns into every record. Snapshot this record's slice, copied.
    turns_base = len(capture.turns)
    start = time.monotonic()
    try:
        result = await brain.run(task.text)
    finally:
        await aclose_all()  # pooled httpx clients belong to this event loop
    total_ms = round((time.monotonic() - start) * 1000.0, 1)

    dispatched = [t.dispatched_t for t in result.timings if t.dispatched_t is not None]
    first_command_ms = round(min(dispatched) * 1000.0, 1) if dispatched else None
    return {
        "task": task.name,
        "text": task.text,
        "image": task.image.name,
        "status": result.status,
        "error": result.error,
        "turns": result.turns,
        "commands": result.commands,
        "total_ms": total_ms,
        "first_command_ms": first_command_ms,
        "events_posted": len(backend.posted),  # planned events; the backend injected nothing
        "frame": {"width": frame.width, "height": frame.height, "jpeg_kb": round(len(frame.jpeg) / 1024)},
        "turns_detail": list(capture.turns[turns_base:]),  # this record's turns only
        "commands_detail": [t.to_dict() for t in result.timings],
    }


_SILENT_OUT = None


def _silent_out():
    """One shared sink for the brain's chatter in quiet mode."""
    global _SILENT_OUT
    if _SILENT_OUT is None:
        import io

        _SILENT_OUT = io.StringIO()
    return _SILENT_OUT


async def run_bench(args) -> dict:
    """Every task x repetition. Returns the run document bench_report reads."""
    tasks = load_tasks(Path(args.tasks), Path(args.images_dir) if args.images_dir else None)
    if args.task:
        wanted = set(args.task)
        missing = wanted - {t.name for t in tasks}
        if missing:
            raise BenchError(f"tasks not in {args.tasks}: {sorted(missing)}")
        tasks = [t for t in tasks if t.name in wanted]
    capture = make_provider(args)
    results = []
    for task in tasks:
        for rep in range(1, args.reps + 1):
            record = await run_one(task, capture, args)
            record["rep"] = rep
            results.append(record)
            first = record["turns_detail"][0] if record["turns_detail"] else {}
            print(
                f"{task.name} #{rep}: {record['status']} turns={record['turns']} cmds={record['commands']} "
                f"total={record['total_ms']:.0f} ms 1st cmd={_fmt(record['first_command_ms'])} "
                f"ttft={_fmt(first.get('ttft_ms'))} out_tok={first.get('output_tokens')}",
                flush=True,
            )
    return {
        "args": {k: v for k, v in vars(args).items()},
        "provider": capture.name,
        "machine": machine(),
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "results": results,
    }


def _fmt(value) -> str:
    return "-" if value is None else f"{value:.0f}"


def machine() -> str:
    """A short description of the box, so results from different machines or
    days are never mixed up (upstream bench_speed's convention)."""
    return (
        f"{platform.machine()}, {platform.system()} {platform.release()}, "
        f"Python {platform.python_version()}, {os.cpu_count() or '?'} CPUs"
    )


# ------------------------------------------------------------------------ main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bench_speed", description=__doc__.split("\n\n")[0])
    ap.add_argument("--tasks", default=str(ROOT / "bench" / "tasks.example.toml"), help="task file (TOML or JSON)")
    ap.add_argument("--images-dir", default=None, help="look up each task's image by file name here instead")
    ap.add_argument("--task", action="append", default=None, help="run only this task name (repeatable)")
    ap.add_argument("--reps", type=int, default=3, help="repetitions per task")
    ap.add_argument("--label", default="speed", help="name of this bench run (goes into the output file)")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible endpoint")
    ap.add_argument("--model", default=None, help="model id (default: first from {base-url}/models)")
    ap.add_argument("--extra-body", default="{}", help='JSON merged into every planner request, '
                        'e.g. \'{"reasoning_effort": "low"}\'')
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--max-seconds", type=float, default=180.0)
    ap.add_argument("--max-tokens", type=int, default=900, help="headroom for reasoning models")
    ap.add_argument("--max-edge", type=int, default=1280, help="frame long edge, as the capture pipeline")
    ap.add_argument("--jpeg-quality", type=int, default=70)
    ap.add_argument("--provider", choices=["openai-compatible", "fake"], default="openai-compatible")
    ap.add_argument("--fake-script", default=None, help="fake provider: reply script file (one reply per turn, '---' separated)")
    ap.add_argument("--fake-ttft-ms", type=float, default=0.0)
    ap.add_argument("--fake-chunk-ms", type=float, default=0.0)
    ap.add_argument("--out", default=None, help="run file (default bench/results/speed-<label>.json)")
    ap.add_argument("--verbose", action="store_true", help="show the brain's own output")
    ap.add_argument("--list", action="store_true", help="list the tasks and exit")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        tasks = load_tasks(Path(args.tasks), Path(args.images_dir) if args.images_dir else None)
    except BenchError as exc:
        print(f"bench_speed: {exc}", file=sys.stderr)
        return 2
    if args.list:
        for task in tasks:
            print(f"{task.name}: {task.text}  [image: {task.image}]")
        return 0
    try:
        parse_extra_body(args.extra_body)
        doc = asyncio.run(run_bench(args))
    except BenchError as exc:
        print(f"bench_speed: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("bench_speed: interrupted", file=sys.stderr)
        return 130
    out = Path(args.out) if args.out else ROOT / "bench" / "results" / f"speed-{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nrun file: {out}")
    print(f"machine: {doc['machine']}  provider: {doc['provider']}")
    # The same table bench_report renders, so one command shows the numbers.
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import bench_report

        print()
        print(bench_report.render_doc(doc))
    except Exception as exc:  # a broken summary must not lose the run file
        print(f"(summary unavailable: {exc})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
