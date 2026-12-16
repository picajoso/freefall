"""scripts/bench_report.py renders medians and p95 from raw bench_speed run
files and compares two of them. Pure JSON in, markdown out: no provider, no
network, no desktop."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "bench_report.py"
pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="needs scripts/bench_report.py")


@pytest.fixture(scope="module")
def report():
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("bench_report", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bench_report"] = mod
    spec.loader.exec_module(mod)
    yield mod
    sys.modules.pop("bench_report", None)
    sys.path.remove(str(SCRIPT.parent))


def make_doc(label: str, totals: list[float], ttfts: list[float], status="done", turns=1) -> dict:
    return {
        "args": {"label": label, "base_url": "http://x/v1", "model": "m", "extra_body": "{}", "reps": len(totals)},
        "provider": "test:provider",
        "machine": "test machine",
        "date": "2026-01-01 00:00:00",
        "results": [
            {
                "task": "tarea",
                "text": "haz algo",
                "image": "img.png",
                "rep": i + 1,
                "status": status,
                "error": None,
                "turns": turns,
                "commands": 2,
                "total_ms": total,
                "first_command_ms": None if total is None else total / 2,
                "events_posted": 3,
                "frame": {"width": 800, "height": 600, "jpeg_kb": 30},
                "turns_detail": [{
                    "ttft_ms": ttft,
                    "transport_ms": None,
                    "inference_ms": ttft,
                    "generation_ms": None if ttft is None else ttft * 2,
                    "input_tokens": 500,
                    "output_tokens": 40,
                    "finish_reason": "stop",
                }],
                "commands_detail": [],
            }
            for i, (total, ttft) in enumerate(zip(totals, ttfts))
        ],
    }


# --------------------------------------------------------------------- pct
def test_pct_interpolates_and_survives_empty(report):
    assert report.pct([1, 2, 3], 0.5) == 2
    assert report.pct([0, 10], 0.25) == 2.5
    assert report.pct([], 0.5) is None
    assert report.pct([None, 5, None], 0.5) == 5


# ----------------------------------------------------------------- summary
def test_summary_shows_median_and_p95_per_task(report):
    doc = make_doc("base", totals=[100, 200, 300], ttfts=[30, 40, 50])
    text = report.render_doc(doc)
    # p50 of [100 200 300] is 200; p95 interpolates to 200 + 100 * 0.9 = 290.
    assert "200 / 290" in text
    assert "40 / 49" in text  # ttft p50 / p95
    assert "| tarea | 3/3 |" in text
    assert "bench `base`" in text


def test_summary_counts_only_done_and_unverified(report):
    doc = make_doc("base", totals=[100], ttfts=[10], status="timeout")
    assert "| tarea | 0/1 |" in report.render_doc(doc)


def two_task_doc() -> dict:
    """Synthetic run with two tasks whose numbers differ on purpose. If any
    column leaked values across tasks (the bug seen on a real run file, where
    every record carried the whole run's turns), the rows below would agree
    with the run as a whole instead of with their own task."""

    def record(task, rep, status, total, ttft, out_tok, turns):
        return {
            "task": task,
            "text": "haz algo",
            "image": "img.png",
            "rep": rep,
            "status": status,
            "error": None if status == "done" else "max turns reached",
            "turns": turns,
            "commands": turns,
            "total_ms": total,
            "first_command_ms": total / 2,
            "events_posted": 3,
            "frame": {"width": 800, "height": 600, "jpeg_kb": 30},
            "turns_detail": [{
                "ttft_ms": ttft,
                "transport_ms": None,
                "inference_ms": ttft,
                "generation_ms": ttft * 2,
                "input_tokens": 500,
                "output_tokens": out_tok,
                "finish_reason": "stop",
            }],
            "commands_detail": [],
        }

    return {
        "args": {"label": "synthetic", "base_url": "http://x/v1", "model": "m",
                 "extra_body": "{}", "reps": 2},
        "provider": "test:provider",
        "machine": "test machine",
        "date": "2026-01-01 00:00:00",
        "results": [
            record("rapida", 1, "done", 100, 20, 10, 1),
            record("rapida", 2, "done", 300, 60, 10, 1),
            record("lenta", 1, "done", 500, 200, 100, 2),
            record("lenta", 2, "max_turns", 700, 600, 100, 2),
        ],
    }


def test_summary_computes_every_column_per_task(report):
    # Row layout after split("|"): '', task, ok, total, 1st cmd, ttft, turns, tok/turn.
    lines = report.render_doc(two_task_doc()).splitlines()
    rows = {line.split("|")[1].strip(): [c.strip() for c in line.split("|")]
            for line in lines if line.startswith("| rapida") or line.startswith("| lenta")}
    rapida, lenta = rows["rapida"], rows["lenta"]
    # ttft p50 / p95 from each task's own reps: [20, 60] -> 40 / 58,
    # [200, 600] -> 400 / 580. Over the whole run they would be 130 / 540.
    assert rapida[5] == "40 / 58"
    assert lenta[5] == "400 / 580"
    # out tok/turn per task: rapida 20 tok / 2 turns = 10, lenta 200 / 4 = 50.
    assert rapida[7] == "10"
    assert lenta[7] == "50"
    # ok distinguishes done from max_turns: rapida finished both reps, lenta one.
    assert rapida[2] == "2/2"
    assert lenta[2] == "1/2"


def test_summary_missing_values_render_as_dash(report):
    doc = make_doc("base", totals=[None], ttfts=[None])
    text = report.render_doc(doc)
    assert "| tarea | 1/1 | - | - | - |" in text


# --------------------------------------------------------------- comparison
def test_compare_two_runs_shows_percent_change(report):
    a = make_doc("low", totals=[100, 100], ttfts=[30, 30])
    b = make_doc("high", totals=[150, 150], ttfts=[60, 60])
    text = report.compare(a, b)
    assert "+50.0%" in text  # total median 100 -> 150
    assert "+100.0%" in text  # ttft median 30 -> 60
    assert "total" in text and "ttft (turn 1)" in text


def test_compare_handles_missing_side(report):
    a = make_doc("a", totals=[100], ttfts=[10])
    b = make_doc("b", totals=[None], ttfts=[None])
    text = report.compare(a, b)
    assert "| tarea | total | 100 | - | - |" in text


def test_render_two_files_includes_comparison(report, tmp_path):
    pa = tmp_path / "a.json"
    pb = tmp_path / "b.json"
    pa.write_text(json.dumps(make_doc("low", totals=[100], ttfts=[10])), encoding="utf-8")
    pb.write_text(json.dumps(make_doc("high", totals=[200], ttfts=[20])), encoding="utf-8")
    text = report.render([pa, pb])
    assert "## comparison" in text
    assert text.count("| task | ok |") == 2  # one table per run


# ------------------------------------------------------------------- errors
def test_load_run_rejects_foreign_json(report, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        report.load_run(bad)
    with pytest.raises(SystemExit):
        report.load_run(tmp_path / "missing.json")


def test_main_writes_markdown(report, tmp_path, capsys):
    run = tmp_path / "run.json"
    run.write_text(json.dumps(make_doc("base", totals=[100, 200], ttfts=[10, 20])), encoding="utf-8")
    out = tmp_path / "REPORT.md"
    assert report.main([str(run), "--out", str(out)]) == 0
    assert "| tarea |" in out.read_text(encoding="utf-8")
    assert "wrote" in capsys.readouterr().out
