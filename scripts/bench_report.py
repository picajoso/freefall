"""Markdown summary of bench_speed.py run files, and a comparison of two runs.

    .venv/bin/python scripts/bench_report.py bench/results/speed-base.json
    .venv/bin/python scripts/bench_report.py bench/results/speed-low.json \
        bench/results/speed-high.json          # side-by-side comparison

One run file renders one table: per task, median and p95 of the latencies the
raw runs recorded (nothing is re-measured here, so every number in the report
traces back to a run file). Two files render each table plus a per-task delta
section, which is how reasoning_effort levels get compared:

    bench_speed.py --extra-body '{"reasoning_effort": "low"}'   --label low
    bench_speed.py --extra-body '{"reasoning_effort": "high"}'  --label high
    bench_report.py bench/results/speed-low.json bench/results/speed-high.json

The script has no Freefall imports: it only reads JSON the bench wrote, so it
runs anywhere and its tests need no provider, image or desktop.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# (result key, table column, comparison label). first_command and ttft are the
# two felt latencies; total is the whole task.
METRICS = (
    ("total_ms", "total", "total"),
    ("first_command_ms", "1st cmd", "1st command"),
    ("ttft_ms", "ttft", "ttft (turn 1)"),
)
OK_STATUSES = ("done", "unverified")


def pct(xs: list[float], q: float) -> float | None:
    """Linear-interpolated percentile, or None for no values (upstream convention)."""
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def load_run(path: Path) -> dict:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"bench_report: cannot read {path}: {exc}")
    if not isinstance(doc.get("results"), list):
        raise SystemExit(f"bench_report: {path} has no 'results' list (not a bench_speed run file?)")
    return doc


def first_ttft(record: dict) -> float | None:
    detail = record.get("turns_detail") or []
    return detail[0].get("ttft_ms") if detail else None


def summarize(doc: dict) -> str:
    """One task-row table: medians and p95 over the repetitions of each task.

    Every column is computed only from that task's own records, never from the
    whole run: ttft p50/p95 reads each record's first turn, out tok/turn sums
    that task's turns only, and the ok column counts that task's done /
    unverified statuses against the rest (max_turns, error, timeout...). This
    relies on each record's turns_detail holding that record's turns and no
    others -- bench_speed.py snapshots the shared TimingCapture list per
    record, so tasks of one run never mix numbers."""
    by_task: dict[str, list[dict]] = {}
    for record in doc["results"]:
        by_task.setdefault(record["task"], []).append(record)
    head = (
        "| task | ok | "
        + " | ".join(f"{label} p50 / p95 (ms)" for _, label, _ in METRICS)
        + " | turns | out tok/turn |"
    )
    rows = [head, "|---|---:|" + "---:|" * (len(METRICS) + 2)]
    for name, records in by_task.items():
        cells = []
        for key, _, _ in METRICS:
            xs = [first_ttft(r) if key == "ttft_ms" else r.get(key) for r in records]
            m, p = pct(xs, 0.5), pct(xs, 0.95)
            cells.append("-" if m is None else f"{m:.0f} / {p:.0f}")
        ok = sum(1 for r in records if r.get("status") in OK_STATUSES)
        turns = pct([r.get("turns") for r in records], 0.5)
        tok_total = sum(t.get("output_tokens") or 0 for r in records for t in (r.get("turns_detail") or []))
        turn_sum = sum(r.get("turns") or 0 for r in records)
        tok_per_turn = tok_total / turn_sum if turn_sum else None
        rows.append(
            f"| {name} | {ok}/{len(records)} | "
            + " | ".join(cells)
            + f" | {'-' if turns is None else f'{turns:.1f}'}"
            + f" | {'-' if not tok_per_turn else f'{tok_per_turn:.0f}'} |"
        )
    return "\n".join(rows)


def _median_of(doc: dict, task: str, key: str) -> float | None:
    records = [r for r in doc["results"] if r["task"] == task]
    xs = [first_ttft(r) if key == "ttft_ms" else r.get(key) for r in records]
    return pct(xs, 0.5)


def compare(doc_a: dict, doc_b: dict) -> str:
    """Per task and metric: median A, median B and the change B brings."""
    tasks = list(dict.fromkeys([r["task"] for r in doc_a["results"]] + [r["task"] for r in doc_b["results"]]))
    rows = ["| task | metric | " + str(doc_a.get("args", {}).get("label", "A")) + " | "
            + str(doc_b.get("args", {}).get("label", "B")) + " | change |",
            "|---|---|---:|---:|---:|"]
    for task in tasks:
        for key, label, full in METRICS:
            a = _median_of(doc_a, task, key)
            b = _median_of(doc_b, task, key)
            if a is None and b is None:
                change = "-"
            elif a is None or b is None or a == 0:
                change = "-"
            else:
                delta = (b - a) / a * 100.0
                change = f"{delta:+.1f}%"
            rows.append(
                f"| {task} | {full} | {'-' if a is None else f'{a:.0f}'} | "
                f"{'-' if b is None else f'{b:.0f}'} | {change} |"
            )
    return "\n".join(rows)


def render_doc(doc: dict) -> str:
    """The summary table of one run document, with its provenance header."""
    args = doc.get("args", {})
    lines = [
        f"# bench `{args.get('label', '?')}`",
        "",
        f"- date: {doc.get('date', '?')}",
        f"- machine: {doc.get('machine', '?')}",
        f"- provider: {doc.get('provider', '?')}",
        f"- base url: {args.get('base_url', '?')}  model: {args.get('model') or '(auto)'}",
        f"- extra body: {args.get('extra_body', '{}')}  reps: {args.get('reps', '?')}",
        "",
        summarize(doc),
    ]
    return "\n".join(lines)


def render(paths: list[Path]) -> str:
    docs = [load_run(p) for p in paths]
    parts = [render_doc(doc) for doc in docs]
    if len(docs) == 2:
        parts.append(f"\n## comparison: {paths[0].name} vs {paths[1].name}\n")
        parts.append(compare(docs[0], docs[1]))
    return "\n\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bench_report", description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", help="run files written by bench_speed.py (one for a summary, two to compare)")
    ap.add_argument("--out", default=None, help="write the markdown here instead of stdout")
    args = ap.parse_args(argv)
    text = render([Path(p) for p in args.runs])
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"bench_report: wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
