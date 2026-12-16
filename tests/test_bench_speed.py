"""scripts/bench_speed.py runs offline: task parsing, frame building, one
DRY-RUN Brain run against the scripted provider, and the run-file shape.
No network, no model, no desktop (the bench itself never injects input)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "bench_speed.py"
pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="needs scripts/bench_speed.py")


@pytest.fixture(scope="module")
def bench():
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("bench_speed", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bench_speed"] = mod  # its dataclasses look themselves up there
    spec.loader.exec_module(mod)
    yield mod
    sys.modules.pop("bench_speed", None)
    sys.path.remove(str(SCRIPT.parent))


def make_image(tmp_path: Path, name: str = "img.png", size=(800, 600)) -> Path:
    path = tmp_path / name
    Image.new("RGB", size, (180, 40, 40)).save(path)
    return path


def write_toml_tasks(tmp_path: Path) -> Path:
    make_image(tmp_path)
    path = tmp_path / "tasks.toml"
    path.write_text(
        '[[task]]\nname = "t1"\ntext = "haz algo con la ventana"\nimage = "img.png"\n',
        encoding="utf-8",
    )
    return path


def parse(bench, argv: list[str]):
    return bench.build_parser().parse_args(argv)


# ------------------------------------------------------------------ task files
def test_load_tasks_toml(bench, tmp_path):
    tasks = bench.load_tasks(write_toml_tasks(tmp_path))
    assert len(tasks) == 1
    assert tasks[0].name == "t1"
    assert tasks[0].text == "haz algo con la ventana"
    assert tasks[0].image == tmp_path / "img.png"  # relative to the task file


def test_load_tasks_json(bench, tmp_path):
    make_image(tmp_path)
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps({"tasks": [{"name": "t1", "text": "haz algo", "image": "img.png"}]}), encoding="utf-8")
    tasks = bench.load_tasks(path)
    assert tasks[0].name == "t1" and tasks[0].image == tmp_path / "img.png"


def test_load_tasks_images_dir_override(bench, tmp_path):
    write_toml_tasks(tmp_path)
    elsewhere = tmp_path / "other"
    elsewhere.mkdir()
    Image.new("RGB", (10, 10)).save(elsewhere / "img.png")
    tasks = bench.load_tasks(tmp_path / "tasks.toml", images_dir=elsewhere)
    assert tasks[0].image == elsewhere / "img.png"


def test_load_tasks_errors(bench, tmp_path):
    empty = tmp_path / "empty.toml"
    empty.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(bench.BenchError):
        bench.load_tasks(empty)
    no_text = tmp_path / "no-text.toml"
    no_text.write_text('[[task]]\nname = "t"\nimage = "a.png"\n', encoding="utf-8")
    with pytest.raises(bench.BenchError):
        bench.load_tasks(no_text)


# ---------------------------------------------------------------------- frames
def test_make_frame_downscales_and_encodes_like_the_capture_pipeline(bench, tmp_path):
    path = make_image(tmp_path, size=(800, 600))
    frame = bench.make_frame(path, clock_t=0.5, max_edge=400, jpeg_quality=70)
    assert (frame.width, frame.height) == (400, 300)
    assert frame.jpeg[:2] == b"\xff\xd8"  # a real JPEG, as the brain expects
    assert frame.display is not None and frame.display.scale == 1.0
    assert frame.t == 0.5


def test_make_frame_missing_image_raises(bench, tmp_path):
    with pytest.raises(bench.BenchError):
        bench.make_frame(tmp_path / "nope.png", clock_t=0.0, max_edge=1280, jpeg_quality=70)


# -------------------------------------------------------------------- provider
def test_parse_extra_body(bench):
    assert bench.parse_extra_body("{}") == {}
    assert bench.parse_extra_body('{"reasoning_effort": "low"}') == {"reasoning_effort": "low"}
    with pytest.raises(bench.BenchError):
        bench.parse_extra_body("{not json")
    with pytest.raises(bench.BenchError):
        bench.parse_extra_body("[1, 2]")


def test_extra_body_cannot_override_adapter_keys(bench, tmp_path):
    argv = ["--provider", "fake", "--extra-body", '{"model": "evil"}']
    with pytest.raises(bench.BenchError):
        bench.make_provider(parse(bench, argv))


def test_detect_model_reads_the_listing(bench, monkeypatch):
    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [{"id": "qwen4-local"}]}

    calls = []

    def fake_get(url, timeout=None, headers=None):
        calls.append(url)
        return Resp()

    monkeypatch.setattr(bench.httpx, "get", fake_get)
    assert bench.detect_model("http://127.0.0.1:8084/v1") == "qwen4-local"
    assert calls == ["http://127.0.0.1:8084/v1/models"]


def test_detect_model_no_models_raises(bench, monkeypatch):
    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": []}

    monkeypatch.setattr(bench.httpx, "get", lambda url, timeout=None, headers=None: Resp())
    with pytest.raises(bench.BenchError):
        bench.detect_model("http://127.0.0.1:8084/v1")


# ------------------------------------------------------ detect_model auth
def mock_models_listing(bench, monkeypatch, seen: dict):
    """Route bench.httpx.get through httpx.MockTransport so the test sees the
    exact request detect_model sends. The handler returns a one-model listing
    and records the authorization header of each request into `seen`."""
    import httpx

    def handler(request):
        seen["authorization"] = request.headers.get("authorization")
        return httpx.Response(200, json={"data": [{"id": "ninfer-local"}]})

    def mock_get(url, timeout=None, headers=None):
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            return client.get(url, timeout=timeout, headers=headers)

    monkeypatch.setattr(bench.httpx, "get", mock_get)


def test_detect_model_sends_bearer_header_when_key_set(bench, monkeypatch):
    # ninfer answers 401 to an unauthenticated /models listing, so the bench
    # must send the same bearer token the provider uses for chat requests.
    monkeypatch.setenv(bench.KEY_ENV, "bench-test-key")
    seen = {}
    mock_models_listing(bench, monkeypatch, seen)
    assert bench.detect_model("http://127.0.0.1:8084/v1") == "ninfer-local"
    assert seen["authorization"] == "Bearer bench-test-key"


def test_detect_model_without_key_sends_no_auth_header(bench, monkeypatch):
    # No key in the environment: the listing goes out bare, like before the
    # key support existed (servers that need no auth keep working).
    monkeypatch.delenv(bench.KEY_ENV, raising=False)
    seen = {}
    mock_models_listing(bench, monkeypatch, seen)
    assert bench.detect_model("http://127.0.0.1:8084/v1") == "ninfer-local"
    assert seen["authorization"] is None


# ------------------------------------------------------------------- one run
def test_run_one_is_dry_run_and_measures_everything(bench, tmp_path):
    tasks_path = write_toml_tasks(tmp_path)
    script = tmp_path / "script.txt"
    script.write_text('press cmd+space\ntype "hola"\ndone "listo"\n', encoding="utf-8")
    args = parse(bench, [
        "--provider", "fake", "--tasks", str(tasks_path), "--fake-script", str(script),
        "--fake-ttft-ms", "40", "--reps", "1",
    ])
    task = bench.load_tasks(tasks_path)[0]
    capture = bench.make_provider(args)
    record = asyncio.run(bench.run_one(task, capture, args))
    assert record["status"] in ("done", "unverified", "max_turns")
    assert record["turns"] >= 1 and record["commands"] == 3
    assert record["total_ms"] > 0
    assert record["first_command_ms"] is not None and record["first_command_ms"] >= 0
    # The scripted provider streams in chunks: the wrapper saw its timing.
    first = record["turns_detail"][0]
    assert first["ttft_ms"] is not None and first["ttft_ms"] >= 30  # the simulated prefill
    # DryRunBackend recorded the input events; nothing was injected anywhere.
    assert record["events_posted"] > 0
    assert record["frame"]["width"] == 800 and record["frame"]["height"] == 600
    assert record["commands_detail"][0]["command"].startswith("press")


def test_run_bench_repeats_and_writes_the_run_doc(bench, tmp_path):
    tasks_path = write_toml_tasks(tmp_path)
    out = tmp_path / "run.json"
    args = parse(bench, ["--provider", "fake", "--tasks", str(tasks_path), "--reps", "2", "--out", str(out)])
    doc = asyncio.run(bench.run_bench(args))
    assert len(doc["results"]) == 2
    assert [r["rep"] for r in doc["results"]] == [1, 2]
    assert doc["provider"].startswith("fake")
    assert doc["machine"] and doc["date"]
    assert doc["args"]["reps"] == 2


def test_run_bench_keeps_each_records_turns_detail_to_its_own_turns(bench, tmp_path):
    """Regression: run_one used to store the live TimingCapture list in every
    record, so after serialization each record carried the whole run's turns
    and bench_report showed one task's ttft and tokens for all tasks."""
    make_image(tmp_path)
    tasks_path = tmp_path / "tasks.toml"
    tasks_path.write_text(
        '[[task]]\nname = "t1"\ntext = "primera tarea"\nimage = "img.png"\n\n'
        '[[task]]\nname = "t2"\ntext = "segunda tarea"\nimage = "img.png"\n',
        encoding="utf-8",
    )
    script = tmp_path / "script.txt"
    script.write_text('press cmd+space\ntype "hola"\ndone "listo"\n', encoding="utf-8")
    args = parse(bench, ["--provider", "fake", "--tasks", str(tasks_path),
                         "--fake-script", str(script), "--reps", "1"])
    doc = asyncio.run(bench.run_bench(args))
    doc = json.loads(json.dumps(doc))  # aliasing only shows up after serialization
    assert len(doc["results"]) == 2
    for record in doc["results"]:
        # one planner turn == one provider stream == one turns_detail entry;
        # with the shared-list bug each record carried both tasks' turns.
        assert len(record["turns_detail"]) == record["turns"] >= 1


def test_main_list_and_write(bench, tmp_path, capsys):
    tasks_path = write_toml_tasks(tmp_path)
    assert bench.main(["--list", "--tasks", str(tasks_path)]) == 0
    assert "t1" in capsys.readouterr().out
    out = tmp_path / "run.json"
    rc = bench.main(["--provider", "fake", "--tasks", str(tasks_path), "--reps", "1", "--out", str(out)])
    assert rc == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert len(doc["results"]) == 1
    assert "| task |" in capsys.readouterr().out  # the summary table prints too
