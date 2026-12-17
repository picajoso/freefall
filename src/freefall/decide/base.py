"""Decider contract: bounded, typed judgments answered by a fast backend.

Backends: OpenAI Decisions API (`openai:<model>`), structured output on any
provider (`structured:<provider spec>`), TypeSafe Jev (`jev:...`), and the
offline `local` heuristic decider in `decide/local.py`.

Adapter convention: each backend module exposes
`create(spec_rest: str, config) -> Decider`, where `spec_rest` is the decider
string after the first colon (for "structured:openrouter:x/y" it is
"openrouter:x/y").
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, Sequence, runtime_checkable

from ..types import Frame

__all__ = [
    "Question",
    "Answer",
    "Decider",
    "Frame",
    "addressed_to_agent",
    "target",
    "step_done",
    "effect",
    "risk",
    "needs_replan",
    "new_request",
]


@dataclass
class Question:
    name: str
    kind: Literal["predicate", "choice", "score"]
    instructions: str
    options: list[str] | None = None  # for choice
    levels: int | None = None  # for score (2-10)


@dataclass
class Answer:
    name: str
    kind: str
    probability: float | None = None  # predicate
    choice: str | None = None  # choice
    probabilities: dict[str, float] | None = None
    score: float | None = None  # score (0 .. levels-1; may be fractional)
    latency_ms: float = 0.0
    backend: str = ""
    confidence: float | None = None  # choice confidence when the backend reports it (Decisions API)


@runtime_checkable
class Decider(Protocol):
    name: str

    async def decide(
        self,
        questions: list[Question],
        *,
        text: str = "",
        images: Sequence[Frame] = (),
        state: dict | None = None,
    ) -> list[Answer]: ...


# The standard questions. Builders keep wording in one place
# so every backend sees identical instructions.


def addressed_to_agent() -> Question:
    return Question(
        name="addressed_to_agent",
        kind="predicate",
        instructions=(
            "Is this transcript chunk a request or instruction addressed to the computer "
            "assistant (as opposed to background talk, a phone call, or the user talking "
            "to someone else)?"
        ),
    )


def target(options: list[str]) -> Question:
    return Question(
        name="target",
        kind="choice",
        instructions=(
            "The user referred to something on screen (for example 'this' or 'that'). "
            "Which candidate element do they most likely mean?"
        ),
        options=options,
    )


def step_done() -> Question:
    # The whole-task verdict ("stop"): one action having worked is not enough
    # to stop, so this never asks about a single expected effect — the
    # `effect` question below carries that, and the two travel in one call.
    # Strict wording (MiniSkydive agent/prompts.py): check EVERY part of the
    # task in the latest capture, and never a done when a requested change is
    # not visible on the screen.
    return Question(
        name="step_done",
        kind="predicate",
        instructions=(
            "Looking at the latest screenshot, check EVERY part of the task text one by one: "
            "is each requested change visibly complete in this capture? Only answer true when "
            "every part of the task can be seen finished on the screen. Never say the task is "
            "done when a requested change is not visible: an individual step having worked, or "
            "the agent claiming it worked, is not enough."
        ),
    )


def effect(expected: str) -> Question:
    # The effect of the agent's last mutating actions, declared by the planner
    # itself with an `expect "..."` line (DeskDive's expected_effect): asked
    # together with step_done in one call, because an action can succeed while
    # the larger task still needs more steps.
    return Question(
        name="effect",
        kind="predicate",
        instructions=(
            "Looking at the latest screenshot, is the expected observable effect "
            f"visible? Expected effect: {expected!r}"
        ),
    )


def risk(levels: int = 5) -> Question:
    # Score the action's own immediate effect, never the whole task it belongs
    # to: opening a chat is not sending from it (the real failure: the judge
    # rated 1.00 the click that only opened a chat the user had asked for).
    return Question(
        name="risk",
        kind="score",
        instructions=(
            "Score THIS action's own immediate effect, not the task it belongs to. "
            "High only for: sending a message, email or post (pressing Send, or Return in a "
            "chat or message box), deleting files or data, purchases and payments, entering a "
            "password or other credentials. Opening, selecting or focusing a chat, tab or field "
            "is NOT irreversible and stays low, whatever the task does afterwards "
            "(clicking a chat to open it: low; pressing return in a chat message box: high). "
            "Everything else is low too, even when it changes something: opening, navigating, "
            "scrolling, typing into ordinary fields, editing a draft, saving, closing or quitting "
            "an app, dragging, copying, pasting."
        ),
        levels=levels,
    )


def needs_replan() -> Question:
    return Question(
        name="needs_replan",
        kind="predicate",
        instructions=(
            "Given the latest screenshot and the plan in the text, is the plan stale "
            "(the screen changed in a way that makes the remaining steps wrong, e.g. a "
            "dialog, error, login wall or a different app appeared)?"
        ),
    )


def new_request(task: str, text: str) -> Question:
    # Hands-free mode (freefall listen), asked while the agent works and a new
    # utterance arrives: is this a NEW, different request — the task should be
    # stopped and this run next — or a correction/clarification of the task
    # being run (added to it)? The running task and the words go in the
    # question itself, like `effect` does with its expected effect.
    return Question(
        name="new_request",
        kind="predicate",
        instructions=(
            f"The agent is doing {task!r}. The user just said {text!r}. "
            "Is this a NEW, different request (rather than a correction/"
            "clarification of the current task)?"
        ),
    )
