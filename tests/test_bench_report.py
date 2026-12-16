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
