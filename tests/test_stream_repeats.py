"""A streamed plan never runs the same action twice (Tarea G).

The brain runs each command line as soon as it is complete, so a transport
that hands the same text over twice would click twice. The Codex app-server
can deliver a tool call again (the same callId) after an internal retry, so
its adapter yields positioned `Delta`s and the brain's `StreamGuard` passes
each part of the reply on once, in order. A restart that disagrees with lines
that already ran stops the turn instead of running half of two plans.

No model calls beyond the fake provider and the in-memory Codex, no real
desktop.
"""

import asyncio

import pytest

from freefall.brain.stream_guard import StreamGuard
from freefall.providers.base import Delta, StreamTiming
from freefall.providers.fake import unreliable
from test_brain import make
from test_chatgpt_provider import MSGS, note, run_memory

PLAN = 'click 100 200\ntype "cats"\nclick 300 400\npress return\ndone "searched"\n'


def _clicks(backend):
    return [e.kind for e in backend.posted].count("mouse_down")


def _typed(backend):
    return [e.text for e in backend.posted if e.kind == "unicode"]


# ------------------------------------------------------------- the guard alone


def _through(chunks):
    g = StreamGuard()
    return "".join(g.feed(c) for c in chunks), g


@pytest.mark.parametrize("seed", range(40))
def test_unreliable_delivery_comes_out_once_and_in_order(seed):
    chunks = unreliable(PLAN, 4, seed)
    assert "".join(chunks) != PLAN  # the helper really repeats or reorders
    text, g = _through(chunks)
    assert text == PLAN and g.missing == 0 and g.diverged is None
    assert g.repeats + g.reordered > 0


@pytest.mark.parametrize("seed", range(20))
def test_a_reply_started_over_runs_only_what_is_new(seed):
    chunks = unreliable(PLAN, 4, seed, restart_after=6)
    text, g = _through(chunks)
    assert text == PLAN and g.restarts == 1 and g.diverged is None


def test_a_restart_with_other_lines_is_not_trusted():
    first = [Delta("click 100 200\n", 0), Delta("type ", 14)]
    again = [Delta("click 999 999\n", 0, attempt=1)]
    text, g = _through(first + again)
    assert text == "click 100 200\ntype "  # nothing of the second plan
    assert g.diverged and "different lines" in g.diverged


def test_the_same_offset_with_other_text_is_not_trusted():
    text, g = _through([Delta("click 1 1\n", 0), Delta("click 2 2\n", 0)])
    assert text == "click 1 1\n" and g.diverged


def test_a_gap_that_never_fills_holds_back_what_follows():
    text, g = _through([Delta("click 1 1\n", 0), Delta("click 3 3\n", 20)])
    assert text == "click 1 1\n" and g.missing == 1


def test_late_chunks_from_a_replaced_attempt_are_dropped():
    text, g = _through([Delta("click 1 1\n", 0, 1), Delta("click 1 1\n", 0, 0)])
    assert text == "click 1 1\n" and g.repeats == 1


def test_plain_text_passes_through_including_intended_repeats():
    text, _ = _through(["scroll 1 1 0 300\n", "scroll 1 1 0 300\n"])
    assert text == "scroll 1 1 0 300\nscroll 1 1 0 300\n"


def test_pending_chunks_are_bounded():
    g = StreamGuard()
    for i in range(300):
        g.feed(Delta("x", 10 + i))
    assert g.diverged == "too many chunks out of order"


# --------------------------------------------------------- through the brain


class Replay:
    """Streams canned chunk lists, one list per turn: the guard sits in the
    brain, so any delivery order a test builds reaches the parser as-is."""

    name = "fake:replay"
    model = "replay"
    supports_images = True
    supports_audio_in = False

    def __init__(self, *turns):
        self.turns = list(turns)
        self.calls: list[dict] = []
        self.timing = StreamTiming()

    async def stream(self, messages, *, images=(), **kw):
        self.calls.append({"messages": messages, "images": len(images)})
        idx = min(len(self.calls) - 1, len(self.turns) - 1)
        for d in self.turns[idx]:
            yield d


@pytest.mark.parametrize("seed", range(12))
def test_the_brain_runs_each_line_once_from_an_unreliable_provider(seed):
    brain, _, backend, _ = make(PLAN, max_turns=1)
    brain.provider = Replay(unreliable(PLAN, 4, seed))
    result = asyncio.run(brain.run("search for cats"))
    assert _clicks(backend) == 2 and _typed(backend) == ["cats"]
    assert [t.command for t in result.timings] == [
        "click 100 200",
        'type "cats"',
        "click 300 400",
        "press return",
        'done "searched"',
    ]


def test_a_reply_that_starts_over_does_not_click_again():
    brain, _, backend, _ = make(PLAN, max_turns=1)
    brain.provider = Replay(unreliable(PLAN, 4, 3, restart_after=10))
    asyncio.run(brain.run("search for cats"))
    assert _clicks(backend) == 2 and _typed(backend) == ["cats"]


def test_a_reply_that_starts_over_with_another_plan_stops_the_turn():
    brain, _, backend, _ = make(PLAN, max_turns=2)
    provider = Replay(
        [
            Delta("click 100 200\n", 0),
            Delta("click 999 999\n", 0, attempt=1),  # a retry chose another plan
            Delta('type "never"\n', 14, attempt=1),
        ],
        ['done "ok"\n'],
    )
    brain.provider = provider
    asyncio.run(brain.run("search"))
    assert _clicks(backend) == 1 and _typed(backend) == []
    # The distrust reaches the planner as next-turn feedback: look again.
    ctx = provider.calls[1]["messages"][1].content
    assert "started over with different lines" in ctx


def test_lines_after_a_lost_chunk_never_run():
    brain, _, backend, _ = make(PLAN, max_turns=2)
    provider = Replay(
        [
            Delta("click 100 200\n", 0),
            Delta('type "late"\n', 30),  # the 14..30 gap never arrives
        ],
        [],  # a second turn with nothing to say: the run ends quietly
    )
    brain.provider = provider
    asyncio.run(brain.run("search"))
    assert _clicks(backend) == 1 and _typed(backend) == []
    ctx = provider.calls[1]["messages"][1].content
    assert "lost in transit" in ctx


# ---------------------------------------------------------------- Codex calls


def _codex(turn):
    """Run one in-memory Codex turn; returns (text, guard, transport). The
    text is what the guard passed on; plain str chunks are the reply as the
    model wrote it."""

    async def consume(p):
        g = StreamGuard()
        text = "".join([g.feed(c) async for c in p.stream(MSGS)])
        return text, g

    (text, g), t = run_memory(turn, consume)
    return text, g, t


def _call(rid, call, lines):
    return {"id": rid, **note("item/tool/call", callId=call, tool="freefall_commands", arguments={"lines": lines})}


def test_a_codex_tool_call_delivered_again_runs_once():
    async def turn(t):
        await t.from_codex.put(_call(7, "c1", ["click 1 1"]))
        await t.from_codex.put(_call(8, "c1", ["click 1 1"]))  # the same call again
        await t.from_codex.put(note("turn/completed", turn={"id": "U", "status": "completed"}))

    text, _g, t = _codex(turn)
    assert text == "click 1 1\n"
    assert {m.get("id") for m in t.sent if "result" in m} >= {7, 8}  # both answered, so Codex never waits


def test_a_codex_retry_continues_the_reply_and_a_second_press_tab_still_runs():
    """Codex saves a finished tool call before it runs it, so a retry
    (willRetry) continues the reply instead of writing it again. A second,
    deliberate `press tab` after the retry is a new line, not a repeat."""

    async def turn(t):
        await t.from_codex.put(_call(7, "c1", ["press tab"]))
        await t.from_codex.put(note("error", error={"message": "stream reset"}, willRetry=True))
        await t.from_codex.put(_call(8, "c2", ["press tab"]))
        await t.from_codex.put(note("turn/completed", turn={"id": "U", "status": "completed"}))

    text, g, _ = _codex(turn)
    assert text == "press tab\npress tab\n"
    assert g.diverged is None


def test_a_call_codex_delivers_again_after_a_retry_still_runs_once():
    async def turn(t):
        await t.from_codex.put(_call(7, "c1", ["click 1 1"]))
        await t.from_codex.put(note("error", error={"message": "stream reset"}, willRetry=True))
        await t.from_codex.put(_call(8, "c1", ["click 1 1"]))  # the same saved call again
        await t.from_codex.put(_call(9, "c2", ['done "ok"']))
        await t.from_codex.put(note("turn/completed", turn={"id": "U", "status": "completed"}))

    text, g, _ = _codex(turn)
    assert text == 'click 1 1\ndone "ok"\n'
    assert g.diverged is None


def test_chat_text_from_a_failed_codex_attempt_is_dropped():
    async def turn(t):
        await t.from_codex.put(note("item/agentMessage/delta", itemId="a", delta="click 1 1\n"))
        await t.from_codex.put(note("error", error={"message": "stream reset"}, willRetry=True))
        await t.from_codex.put(note("item/agentMessage/delta", itemId="b", delta='click 1 1\ndone "ok"'))
        await t.from_codex.put(note("turn/completed", turn={"id": "U", "status": "completed"}))

    text, _, _ = _codex(turn)
    assert text == 'click 1 1\ndone "ok"\n'