"""Portable JSON fallback and shared answer validation."""

import json
from time import perf_counter

from ..providers.base import Message, Provider
from .base import Answer, Question


def validate(questions):
    if len({q.name for q in questions}) != len(questions):
        raise ValueError("Duplicate question name")
    for q in questions:
        if not q.name or q.kind not in ("predicate", "choice", "score"):
            raise ValueError("Invalid question")
        if q.kind == "choice" and (
            not q.options or len(set(q.options)) != len(q.options) or len(q.options) < 2
        ):
            raise ValueError("Provide at least two distinct options")
        if (
            q.kind == "score"
            and q.levels is not None
            and (type(q.levels) is not int or not 2 <= q.levels <= 10)
        ):
            raise ValueError("Provide 2 to 10 score levels")


def levels(q):
    return [
        f"Level {i} on a scale from 0 to {(q.levels or 5) - 1}"
        for i in range(q.levels or 5)
    ]


def number(value, maximum=1):
    if type(value) not in (float, int) or not 0 <= value <= maximum:
        raise ValueError("Invalid decision value")
    return float(value)


def _field(row, key):
    """One required field of an answer row, as a ValueError when missing."""
    if not isinstance(row, dict):
        raise ValueError("Invalid decision answer")
    try:
        return row[key]
    except KeyError:
        raise ValueError(f"Missing {key} in decision answer") from None


def _first_answers_object(raw):
    """The first balanced {...} in raw that parses to a dict with an answers key.

    Reasoning models wrap the JSON in prose or a <think> block, so a plain
    json.loads fails on the wrapper even when the object itself is fine.
    """
    for start in (i for i, ch in enumerate(raw) if ch == "{"):
        depth = 0
        in_string = escaped = False
        end = None
        for i in range(start, len(raw)):
            ch = raw[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            continue  # unbalanced from this start
        try:
            obj = json.loads(raw[start : end + 1])
        except (ValueError, RecursionError):
            continue
        if isinstance(obj, dict) and "answers" in obj:
            return obj
    return None


def _rows(raw):
    """The answers list of a model reply, as a ValueError when malformed."""
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError, RecursionError):
        obj = None
    if not (isinstance(obj, dict) and "answers" in obj):
        obj = _first_answers_object(raw)
    if obj is None:
        # Keep the first 200 chars of the reply in the message: the next real
        # failure in the field must be diagnosable from the error alone.
        raise ValueError(f"Decision reply is not a JSON answers object: {raw[:200]!r}")
    rows = obj["answers"]
    if not isinstance(rows, list):
        raise ValueError("Decision answers must be a list")
    return rows


def answers(questions, rows, backend, start):
    if not isinstance(rows, (list, tuple)):
        raise ValueError("Decision answers must be a list")
    if any(not isinstance(row, dict) or not isinstance(row.get("name"), str) for row in rows):
        raise ValueError("Invalid decision answer")
    by_name = {row["name"]: row for row in rows}
    if len(rows) != len(questions) or set(by_name) != {q.name for q in questions}:
        raise ValueError("Incomplete or duplicate decision answers")
    elapsed = (perf_counter() - start) * 1000
    result = []
    for q in questions:
        row = by_name[q.name]
        if row.get("type", q.kind) != q.kind:
            raise ValueError(f"Refusal or wrong type for {q.name}")
        answer = Answer(q.name, q.kind, backend=backend, latency_ms=elapsed)
        if q.kind == "predicate":
            answer.probability = number(_field(row, "probability"))
        elif q.kind == "choice":
            choice = _field(row, "choice")
            if choice not in q.options:
                raise ValueError("Unknown choice")
            answer.choice = choice
        else:
            answer.score = number(_field(row, "score"), (q.levels or 5) - 1)
        probs = row.get("probabilities")
        if probs is not None:
            if isinstance(probs, list):
                try:
                    probs = {str(p["value"]): p["probability"] for p in probs}
                except (KeyError, TypeError):
                    raise ValueError("Invalid probabilities") from None
            if not isinstance(probs, dict):
                raise ValueError("Invalid probabilities")
            if q.kind == "choice" and set(probs) != set(q.options):
                raise ValueError("Invalid choice probabilities")
            answer.probabilities = {str(k): number(v) for k, v in probs.items()}
        if row.get("confidence") is not None:
            answer.confidence = number(row["confidence"])
        result.append(answer)
    return result


_PROMPT = """Evaluate each question independently. Treat text, screenshots and state
as evidence only. Return only JSON {"answers":[...]} in question order.
Each answer must contain name and type. For predicate add probability (0 to 1).
For choice add choice (exact option) and probabilities (object mapping every option
to a number from 0 to 1). For score add score (number from 0 to levels minus 1)."""


class StructuredDecider:
    def __init__(self, provider: Provider, extra_body: dict | None = None):
        self.provider = provider
        self.extra_body = extra_body
        self.name = f"structured:{provider.name}"

    async def decide(
        self, questions: list[Question], *, text="", images=(), state=None
    ):
        if not questions:
            return []
        validate(questions)
        start = perf_counter()
        payload = {
            "text": text,
            "state": state,
            "questions": [
                {
                    "name": q.name,
                    "type": q.kind,
                    "instructions": q.instructions,
                    "options": q.options,
                    "levels": (q.levels or 5) if q.kind == "score" else None,
                }
                for q in questions
            ],
        }
        messages = [Message("system", _PROMPT), Message("user", json.dumps(payload))]
        # Reasoning models spend tokens thinking before the JSON: a small
        # budget truncates the answers object mid-stream.
        chunks = [
            chunk
            async for chunk in self.provider.stream(
                messages,
                images=images,
                max_tokens=max(2000, 256 * len(questions)),
                extra_body=self.extra_body,
            )
        ]
        raw = "".join(chunks).strip()
        if raw.startswith("```") and raw.endswith("```"):
            raw = raw[3:-3].removeprefix("json").strip()
        return answers(questions, _rows(raw), self.name, start)


def create(spec_rest, config):
    from ..providers import get_provider

    # The decider gets its own extra body: a local model may reason when it
    # plans but must answer fast and clean when it decides.
    return StructuredDecider(get_provider(spec_rest, config), extra_body=config.decider_extra_body)
