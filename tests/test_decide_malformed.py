"""A malformed decision answer must be a ValueError, not KeyError/TypeError.

The deciders treat model output as untrusted input: every other bad value
(wrong type, out-of-range number, unknown choice) is already reported as
ValueError, which callers such as the control channel forward verbatim.
Missing or malformed fields escaped as KeyError/TypeError/AttributeError
instead, so the real reason was replaced by a generic failure message.
Wrapped replies stay parsable (prose or a think block around the JSON) and a
real failure quotes the first chars of the reply in the error.
"""

import asyncio
import json

import pytest

from freefall.decide.base import Question
from freefall.decide.structured import StructuredDecider, answers

Q = Question("done", "predicate", "Is it done?")
GOOD = '{"answers": [{"name": "done", "type": "predicate", "probability": 0.9}]}'


class Reply:
    name = "fixture"

    def __init__(self, raw):
        self.raw = raw

    async def stream(self, messages, *, images=(), max_tokens=0, extra_body=None):
        yield self.raw


def decide(reply):
    return asyncio.run(StructuredDecider(Reply(reply)).decide([Q]))


@pytest.mark.parametrize(
    "reply",
    [
        '{"answers": [{"name": "done"}]}',  # no probability
        '{"answers": [{"name": "done", "type": "predicate"}]}',  # no probability
        '{"answers": [{"name": "done", "type": "predicate", "probabilities": "x"}]}',
        '{"answers": [{"name": "done", "type": "predicate", "probabilities": [{"value": "a"}]}]}',
        '{"answers": [42]}',  # a row that is not an object
        '{"answers": {"done": {"type": "predicate", "probability": 0.5}}}',  # not a list
        '{"no_answers": []}',  # no answers key
    ],
)
def test_malformed_decider_reply_is_a_value_error(reply):
    with pytest.raises(ValueError):
        decide(reply)


@pytest.mark.parametrize(
    "rows",
    [
        [{}],
        [{"name": "done"}],
        [{"name": "done", "type": "predicate"}],
        [{"name": "done", "type": "predicate", "probabilities": "x"}],
        [{"name": "done", "type": "predicate", "probabilities": [{"value": "a"}]}],
        ["not a row"],
    ],
)
def test_answers_rejects_malformed_rows_with_value_error(rows):
    with pytest.raises(ValueError):
        answers([Q], rows, "fixture", 0.0)


def test_answers_keeps_a_valid_answer():
    (answer,) = answers(
        [Q], [{"name": "done", "type": "predicate", "probability": 0.25}], "fixture", 0.0
    )
    assert answer.probability == 0.25


# ----------------------------------------------------- wrapped and cut replies
def test_prose_around_the_json_is_still_parsed():
    (answer,) = decide(f"Sure thing:\n{GOOD}\nHope that helps!")
    assert answer.probability == 0.9


def test_a_think_block_before_the_json_is_still_parsed():
    # The think block carries its own braces; the scanner must skip past it
    # (and its invalid JSON) to the real answers object.
    (answer,) = decide("<think>Is {x} the right value?</think>\n" + GOOD)
    assert answer.probability == 0.9


def test_a_truncated_reply_keeps_a_snippet_in_the_error():
    raw = '{"answers": [{"name": "done", "type": "predicate", "probab'
    with pytest.raises(ValueError) as excinfo:
        decide(raw)
    assert raw[:12] in str(excinfo.value)


class Recording(Reply):
    """A reply provider that records the token budget it was called with."""

    def __init__(self, raw):
        super().__init__(raw)
        self.max_tokens = None

    async def stream(self, messages, *, images=(), max_tokens=0, extra_body=None):
        self.max_tokens = max_tokens
        yield self.raw


def test_the_token_budget_leaves_room_for_reasoning():
    # Reasoning models burn tokens thinking before the JSON: the budget must
    # cover every answer with room to spare, not the old 800-token cap.
    provider = Recording(GOOD)
    asyncio.run(StructuredDecider(provider).decide([Q]))
    assert provider.max_tokens == max(2000, 256 * 1)

    questions = [Question(f"q{i}", "predicate", "Is it done?") for i in range(9)]
    rows = [{"name": q.name, "type": "predicate", "probability": 0.5} for q in questions]
    provider = Recording(json.dumps({"answers": rows}))
    asyncio.run(StructuredDecider(provider).decide(questions))
    assert provider.max_tokens == max(2000, 256 * 9)
