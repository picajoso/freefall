"""Standing voice rules (task D): the grammar, the RuleBook and the listen
integration. Everything offline: the fake brain helpers of tests/test_listen.py
(scripted provider, dry-run backend), no mic, no network, no desktop."""
from __future__ import annotations

import asyncio

import pytest
from test_listen import NullFeed, NoModel, blocking_session, make_session, wait_until

from freefall.rules import (
    MAX_RULES,
    SOUND_EVENT,
    Rule,
    RuleBook,
    ack_text,
    list_text,
    might_be_rule,
    parse_utterance,
)
from freefall.listen import order_loop


def phrase(text: str, action: str) -> Rule:
    return Rule(kind="phrase", trigger=text, action=action, label=text)


# ------------------------------------------------------------------- grammar

def test_phrase_rule_es_quoted_and_unquoted():
    p = parse_utterance('A partir de ahora, cuando diga "abre firefox", pulsa enviar')
    assert p.kind == "set" and p.rule.kind == "phrase"
    assert p.rule.trigger == "abre firefox" and p.rule.action == "pulsa enviar"
    # unquoted: the comma between X and Y is REQUIRED (the STT puts one there)
    p = parse_utterance("a partir de ahora, cuando diga abre firefox, pulsa enviar")
    assert p.rule.trigger == "abre firefox" and p.rule.action == "pulsa enviar"
    # "desde ahora cuando diga ..." variant
    p = parse_utterance("desde ahora cuando diga cierra chrome, borra el historial")
    assert p.rule.trigger == "cierra chrome" and p.rule.action == "borra el historial"


def test_phrase_rule_comma_rules():
    # X quoted: the comma between X and Y is OPTIONAL.
    p = parse_utterance('desde ahora cuando diga "hola" buenos dias')
    assert p.rule.trigger == "hola" and p.rule.action == "buenos dias"
    # X unquoted WITHOUT the comma: no way to tell where X ends -> not a rule.
    assert parse_utterance("cuando diga abre firefox pulsa enviar") is None
    # a quoted X may contain the comma itself
    p = parse_utterance('cuando diga "a, b", pulsa enviar')
    assert p.rule.trigger == "a, b" and p.rule.action == "pulsa enviar"


def test_phrase_rule_en():
    for utt in ('from now on, when I say "open firefox", hit send',
               "from now on, whenever I say open firefox, hit send",
               "every time I say hola, say buenos dias",
               "when I say fuego, apaga todo"):
        p = parse_utterance(utt)
        assert p is not None and p.kind == "set" and p.rule.kind == "phrase", utt
    assert parse_utterance("when I say fuego apaga todo") is None  # no comma


def test_grammar_is_case_accent_and_punctuation_insensitive():
    base = parse_utterance('a partir de ahora, cuando diga "abre firefox", pulsa enviar').rule
    shouty = parse_utterance('A PARTIR DE AHORA, CUANDO DIGA «ABRE FIREFOX», PULSA ENVIAR!').rule
    assert shouty.trigger == base.trigger and shouty.action == base.action
    # accents: "dé una palmada" and "de una palmada" are the same trigger
    a = parse_utterance("cada vez que dé una palmada, pulsa enviar").rule
    b = parse_utterance("cada vez que de una palmada, pulsa enviar").rule
    assert (a.trigger, a.action) == (b.trigger, b.action)


def test_sound_rules_snap_and_clap():
    es_actions = {"cuando chasquee los dedos, pulsa enviar": "pulsa enviar",
                  "cada vez que chasquee los dedos pulsa enviar": "pulsa enviar",
                  "when I snap my fingers, hit send": "hit send",
                  "every time I snap my fingers, hit send": "hit send",
                  "from now on, whenever I snap my fingers, hit send": "hit send"}
    for utt, action in es_actions.items():
        p = parse_utterance(utt)
        assert p.kind == "set" and p.rule.kind == "snap", utt
        assert p.rule.trigger == SOUND_EVENT and p.rule.action == action, utt
        assert p.rule.family == "snap", utt
    # clap maps onto the same internal event
    for utt in ("palmada, pulsa enviar", "cada vez que dé una palmada, pulsa enviar",
               "cuando dar una palmada, haz scroll", "clap, hit send"):
        p = parse_utterance(utt)
        assert p.kind == "set" and p.rule.kind == "snap", utt
        assert p.rule.trigger == SOUND_EVENT, utt  # one internal event kind
        assert p.rule.family == "clap", utt
    # a bare trigger with no action is not a rule (nothing to fire)
    assert parse_utterance("clap") is None
    assert parse_utterance("palmada") is None
    assert parse_utterance("chasquee los dedos") is None


# --------------------------------------------- STT-tolerant sound wording

def test_the_exact_stt_transcript_is_a_snap_rule():
    # Real dry-run: the local STT wrote "Cada vez que chasque los dedos,
    # pulsa Control Enter." — "chasque" for "chasquee" — and the old exact
    # vocabulary missed it, so the utterance reached the planner. It must
    # be a snap rule.
    p = parse_utterance("Cada vez que chasque los dedos, pulsa Control Enter.")
    assert p.kind == "set" and p.rule.kind == "snap"
    assert p.rule.trigger == SOUND_EVENT
    assert p.rule.action == "pulsa control enter"
    assert p.rule.family == "snap"


def test_any_chasq_form_is_a_snap_trigger():
    # chasquee / chasque / chasqueé (folded) / chasqueo / chasquear /
    # chasquido(s): any word starting with "chasq", the fingers phrase
    # optional ("los dedos" / "con los dedos" / "los dedos de la mano").
    for utt in ("chasquee los dedos, pulsa enviar",
                "chasque los dedos, pulsa enviar",
                "chasqueé los dedos, pulsa enviar",
                "chasqueo los dedos, pulsa enviar",
                "chasquear los dedos, pulsa enviar",
                "chasquido, pulsa enviar",
                "chasquidos, pulsa enviar",
                "chasquee con los dedos, pulsa enviar",
                "chasquee los dedos de la mano, pulsa enviar",
                "chasqueo, pulsa enviar",
                "cuando chasque los dedos pulsa enviar"):  # no comma at all
        p = parse_utterance(utt)
        assert p is not None and p.kind == "set" and p.rule.kind == "snap", utt
        assert p.rule.trigger == SOUND_EVENT, utt
        assert p.rule.family == "snap", utt
        assert p.rule.action == "pulsa enviar", utt
    # "haga un chasquido" / "dé un chasquido" (fold: dé -> de)
    for utt in ("haga un chasquido, pulsa enviar",
                "dé un chasquido, pulsa enviar",
                "cuando haga un chasquido pulsa enviar"):
        p = parse_utterance(utt)
        assert p is not None and p.rule.kind == "snap", utt
        assert p.rule.action == "pulsa enviar", utt


def test_clap_wording_is_stt_tolerant():
    for utt in ("palmada, pulsa enviar",
                "palmadas, pulsa enviar",
                "aplauda, pulsa enviar",
                "aplauso, pulsa enviar",
                "cada vez que dé una palmada, pulsa enviar",  # fold: de
                "cuando dar una palmada, haz scroll",
                "palmadas pulsa enviar"):  # comma optional
        p = parse_utterance(utt)
        assert p is not None and p.kind == "set" and p.rule.kind == "snap", utt
        assert p.rule.trigger == SOUND_EVENT, utt
        assert p.rule.family == "clap", utt
    # a mid-word form is not a trigger: "aplaudir" is not "aplauda" + action
    assert parse_utterance("aplaudir el ruido, pulsa enviar") is None


def test_en_snap_and_clap_wording_is_stt_tolerant():
    for utt, family in (("when I snap, hit send", "snap"),
                        ("every time I snapped my fingers, hit send", "snap"),
                        ("snap, hit send", "snap"),
                        ("snaps, hit send", "snap"),
                        ("snapped my fingers, hit send", "snap"),
                        ("when I clap, hit send", "clap"),
                        ("claps, hit send", "clap")):
        p = parse_utterance(utt)
        assert p is not None and p.kind == "set" and p.rule.kind == "snap", utt
        assert p.rule.trigger == SOUND_EVENT, utt
        assert p.rule.family == family, utt
        assert p.rule.action == "hit send", utt


def test_bare_sound_triggers_are_still_not_rules():
    # No action after the sound phrase: nothing to fire, not a rule — the
    # grammar must not manufacture an action from the phrase itself.
    for utt in ("chasquee los dedos", "chasque los dedos", "chasquido",
                "chasqueo", "haga un chasquido", "dé un chasquido",
                "palmada", "palmadas", "aplauda", "aplauso",
                "snap", "snaps", "snapped", "snap my fingers",
                "snapped my fingers", "clap", "claps"):
        assert parse_utterance(utt) is None, utt


def test_clear_and_list_utterances():
    for utt in ("olvida las reglas", "borra las reglas", "olvÍda las reglas!",
               "forget the rules", "forget all the rules"):
        assert parse_utterance(utt).kind == "clear", utt
    for utt in ("qué reglas hay", "dime qué reglas hay", "what rules", "What rules?"):
        assert parse_utterance(utt).kind == "list", utt


def test_ordinary_utterances_are_not_rules():
    for utt in ("abre firefox", "busca gatitos en internet", "hola", "",
               "a partir de ahora me voy"):
        assert parse_utterance(utt) is None, utt


# ------------------------------------------------------------------ RuleBook

def test_max_rules_evicts_the_oldest():
    book = RuleBook()
    for i in range(MAX_RULES + 1):
        book.add(phrase(f"dispara {i}", f"acción {i}"))
    assert len(book) == MAX_RULES
    labels = [r.trigger for r in book.rules]
    assert "dispara 0" not in labels  # the oldest went first
    assert labels[-1] == f"dispara {MAX_RULES}"  # the newest is kept


def test_same_trigger_newest_wins():
    book = RuleBook()
    book.add(phrase("fuego", "apaga la luz"))
    book.add(phrase("fuego", "enciende la radio"))
    assert len(book) == 1
    assert book.rules[0].action == "enciende la radio"
    # sound rules share the one trigger: the newest sound rule wins
    book.add(Rule(kind="snap", trigger=SOUND_EVENT, action="A", label="chasquee los dedos"))
    book.add(Rule(kind="snap", trigger=SOUND_EVENT, action="B", label="clap", family="clap"))
    assert book.sound().action == "B"
    assert book.has_sound()


def test_has_sound():
    book = RuleBook()
    assert not book.has_sound()
    book.add(phrase("fuego", "apaga"))
    assert not book.has_sound()  # phrase rules do not arm the detector
    book.add(Rule(kind="snap", trigger=SOUND_EVENT, action="X", label="clap", family="clap"))
    assert book.has_sound()
    assert book.clear() == 2 and not book.has_sound()


def test_firing_equality_and_fillers():
    book = RuleBook()
    book.add(phrase("abre firefox", "ok"))
    assert book.match("abre firefox") is not None
    assert book.match("ABRE FIREFOX") is not None          # case
    assert book.match("ábrete firefox") is None             # different words
    assert book.match("abre firefox, ya") is not None      # filler after
    assert book.match("venga, abre firefox") is not None   # filler before
    assert book.match("ya, venga, abre firefox") is not None  # at most 2 fillers
    assert book.match("ya, venga, ok, abre firefox") is None  # 3 fillers: no


def test_firing_never_fires_near_matches():
    # The spec: "envíalo todo" must NOT fire "envía" unless equal after
    # fillers — the slack is filler words ONLY, never other words.
    book = RuleBook()
    book.add(phrase("envía", "mandar"))
    assert book.match("envíalo todo") is None
    assert book.match("envía") is not None
    assert book.match("envía, ya") is not None  # equal after a filler


def test_ack_and_list_text():
    rule = parse_utterance("cada vez que dé una palmada, pulsa enviar").rule
    assert ack_text(rule, "es") == "Vale: cada vez que des una palmada, pulsa enviar"
    assert ack_text(rule, "en") == "Got it: every time you clap, pulsa enviar"
    pref = phrase("abre firefox", "pulsa enviar")
    assert ack_text(pref, "es") == "Vale: cuando digas abre firefox, pulsa enviar"
    assert "abre firefox" in list_text([pref], "es")
    assert "No hay reglas" in list_text([], "es")
    assert "no rules" in list_text([], "en")


# ------------------------------------------------------- order_loop: rules

def test_a_rule_utterance_is_never_run_as_an_order(tmp_path):
    # Setting a rule is acknowledged (print + status say) and NOT run as an
    # order: the provider (which fails on any call) is never touched.
    session = make_session(tmp_path, None, provider=NoModel())
    book = RuleBook()
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", 'a partir de ahora, cuando diga "abre firefox", pulsa enviar'))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lines.append,
                       rules=book, lang="es"))
        await wait_until(lambda: any("rule:" in ln for ln in lines),
                         "the rule was never acknowledged")
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    assert lines == ['rule: when "abre firefox" -> pulsa enviar']
    assert session.provider.calls == 0  # not run as an order, no model call
    assert any(f.get("say") == "Vale: cuando digas abre firefox, pulsa enviar"
               for f in feed.updates)
    assert len(book) == 1


def test_a_trigger_fires_its_action_as_an_order(tmp_path):
    # The rule's action goes to instant.match first (no model call), exactly
    # as if the user had said it.
    session = make_session(tmp_path, None, provider=NoModel())
    book = RuleBook()
    book.add(phrase("fuego", "nueva pestaña"))
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "fuego"))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lines.append, rules=book))
        await wait_until(lambda: any(f.get("result") for f in feed.updates),
                         "the fired order never finished")
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    assert lines == ["heard rule_fired: fuego", "heard order: nueva pestaña",
                     "order: nueva pestaña", "instant: press control+t"]
    assert session.provider.calls == 0  # instant first: no model call
    assert any(e.kind == "key_down" and e.key == "t" for e in session.backend.posted)


def test_a_trigger_with_fillers_fires(tmp_path):
    session = make_session(tmp_path, None, provider=NoModel())
    book = RuleBook()
    book.add(phrase("fuego", "nueva pestaña"))
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "fuego, ya"))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lines.append, rules=book))
        await wait_until(lambda: any(f.get("result") for f in feed.updates),
                         "the fired order never finished")
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    assert lines[0] == "heard rule_fired: fuego, ya"
    assert "order: nueva pestaña" in lines


def test_a_non_match_is_an_ordinary_order(tmp_path):
    # "envíalo todo" must not fire the trigger "envía": it is an ordinary
    # order and reaches the model.
    session = make_session(tmp_path, 'done "ok"\n')
    book = RuleBook()
    book.add(phrase("envía", "mandar"))
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "envíalo todo"))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lines.append, rules=book))
        await wait_until(lambda: any(f.get("result") for f in feed.updates),
                         "the order never finished")
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    assert lines == ["heard order: envíalo todo", "order: envíalo todo"]
    assert len(session.provider.calls) == 1  # an ordinary order reached the model
    assert "envíalo todo" in str(session.provider.calls[0]["messages"])


def test_firing_while_busy_queues_after_the_current_order(tmp_path):
    # The spec: a rule that fires while the agent works is queued AFTER the
    # current order — never a correction (brain.add_utterance) and never a
    # stop word.
    session = make_session(tmp_path, ['done "uno"\n', 'done "dos"\n'])
    started = asyncio.Event()
    release = asyncio.Event()
    real_run = session.brain.run
    heard: list[str] = []

    async def blocking_run(text):
        heard.append(text)
        if len(heard) == 1:  # only the first order blocks: the test controls
            started.set()     # exactly when it ends
            await release.wait()
        return await real_run(text)

    session.brain.run = blocking_run
    book = RuleBook()
    book.add(phrase("fuego", "cuenta un chiste"))
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "busca gatitos"))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lines.append, rules=book))
        await started.wait()
        orders.put_nowait(("final", "fuego"))  # the trigger while busy
        await asyncio.sleep(0.05)              # let the inner loop hear it
        release.set()
        await wait_until(lambda: sum(1 for f in feed.updates if f.get("result")) >= 2,
                         "the queued rule order never ran after the current one")
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    assert heard == ["busca gatitos", "cuenta un chiste"]  # queued, not a correction
    assert lines == ["heard order: busca gatitos", "order: busca gatitos",
                     "heard rule_fired: fuego", "heard order: cuenta un chiste",
                     "order: cuenta un chiste"]
    assert len(session.provider.calls) == 2


def test_a_rule_utterance_while_busy_is_acknowledged_not_a_correction(tmp_path):
    session, started, release = blocking_session(tmp_path)
    book = RuleBook()
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "busca gatitos"))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lines.append, rules=book))
        await started.wait()
        orders.put_nowait(("final", "a partir de ahora, cuando diga fuego, apaga todo"))
        await wait_until(lambda: any("rule:" in ln for ln in lines),
                         "the rule heard while busy was never acknowledged")
        release.set()
        await wait_until(lambda: any(f.get("result") for f in feed.updates),
                         "the order never finished")
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    # the rule utterance was acknowledged and never started an order: the
    # only "order:" line is the first one, and the provider ran once.
    assert [ln for ln in lines if ln.startswith("order:")] == ["order: busca gatitos"]
    assert 'rule: when "fuego" -> apaga todo' in lines
    assert len(book) == 1
    assert len(session.provider.calls) == 1  # the rule did not start an order


def test_clear_and_list_through_order_loop(tmp_path):
    session = make_session(tmp_path, None, provider=NoModel())
    book = RuleBook()
    book.add(phrase("fuego", "apaga todo"))
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "olvida las reglas"))
    orders.put_nowait(("final", "qué reglas hay"))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lines.append, rules=book))
        await wait_until(lambda: len(lines) >= 2, "clear/list never answered")
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    assert lines == ["rules: cleared 1",
                     "rules: No hay reglas. Di «a partir de ahora, cuando diga X, Y» para crear una."]
    assert any("No hay reglas" in (f.get("say") or "") for f in feed.updates)
    assert session.provider.calls == 0


def test_a_snap_event_fires_the_sound_rule(tmp_path):
    # The transient detector emits ("snap", "") into the orders queue; the
    # session fires the sound rule's action (instant first: no model call).
    session = make_session(tmp_path, None, provider=NoModel())
    book = RuleBook()
    book.add(Rule(kind="snap", trigger=SOUND_EVENT, action="nueva pestaña",
                  label="chasquee los dedos", family="snap"))
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("snap", ""))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lines.append, rules=book))
        await wait_until(lambda: any(f.get("result") for f in feed.updates),
                         "the snap never fired the sound rule")
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    assert lines == ["heard rule_fired", "heard order: nueva pestaña",
                     "order: nueva pestaña", "instant: press control+t"]
    assert session.provider.calls == 0


def test_rules_are_session_only(tmp_path):
    # A fresh session starts with an empty book: nothing is persisted.
    assert len(RuleBook()) == 0


# ------------------------------------------- intents never start rule orders

def test_a_rule_utterance_intent_never_starts_an_order(tmp_path):
    # Real dry-run log (voice-file through Piper): the PARTIAL of a rule
    # utterance started a planner order ("order: A partir de ahora, cuando
    # diga enviar, pulsa Control Enter.") and the final then added the rule
    # — the rule utterance ran as an order AND was acked. A rule utterance
    # is NEVER run as an order: the intent is held back, the final
    # acknowledges the rule, zero orders run (NoModel fails on any call).
    session = make_session(tmp_path, None, provider=NoModel())
    book = RuleBook()
    orders: asyncio.Queue = asyncio.Queue()
    utterance = "A partir de ahora, cuando diga enviar, pulsa Control Enter"
    orders.put_nowait(("intent", utterance))
    orders.put_nowait(("final", utterance + "."))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lines.append,
                       rules=book, lang="es"))
        await wait_until(lambda: any("rule:" in ln for ln in lines),
                         "the rule was never acknowledged")
        await asyncio.sleep(0.05)  # let the queue drain before stopping
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    assert lines == ['rule: when "enviar" -> pulsa control enter']  # no "order:" line
    assert session.provider.calls == 0  # zero orders ran
    assert len(book) == 1


def test_a_truncated_rule_partial_is_held_back_by_its_intro(tmp_path):
    # A partial heard only halfway ("desde ahora cuando") parses as nothing
    # yet and matches no trigger: the intro prefix alone must hold it back —
    # no order may start from it; the full final still adds the rule.
    assert not parse_utterance("desde ahora cuando")  # the partial alone is no rule
    session = make_session(tmp_path, None, provider=NoModel())
    book = RuleBook()
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("intent", "desde ahora cuando"))
    orders.put_nowait(("final", "desde ahora cuando diga hola, buenos dias"))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lines.append,
                       rules=book, lang="es"))
        await wait_until(lambda: any("rule:" in ln for ln in lines),
                         "the rule was never acknowledged")
        await asyncio.sleep(0.05)
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    assert lines == ['rule: when "hola" -> buenos dias']
    assert session.provider.calls == 0
    assert len(book) == 1


def test_a_trigger_partial_fires_the_rule_once_not_twice(tmp_path):
    # Real dry-run log: the intent "Enviar." ran a planner order (it clicked
    # a terminal) and the final then matched the rule and queued the action
    # — the trigger ran TWICE. The intent fires a rule, so it is held back:
    # exactly one order runs, the rule's action (instant: no model call).
    session = make_session(tmp_path, None, provider=NoModel())
    book = RuleBook()
    book.add(phrase("enviar", "pulsa control enter"))
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("intent", "Enviar."))
    orders.put_nowait(("final", "Enviar."))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lines.append, rules=book))
        await wait_until(lambda: any(f.get("result") for f in feed.updates),
                         "the fired order never finished")
        await asyncio.sleep(0.05)
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    assert lines == ["heard rule_fired: Enviar.", "heard order: pulsa control enter",
                     "order: pulsa control enter", "instant: press control+return"]
    assert session.provider.calls == 0  # the action is instant: no planner call


def test_might_be_rule_holds_back_partials_a_rule_may_claim():
    book = RuleBook()
    book.add(phrase("enviar", "pulsa control enter"))
    # (a) parses as a rule utterance
    assert might_be_rule("a partir de ahora, cuando diga enviar, pulsa control enter")
    # (b) fires a trigger of the book
    assert might_be_rule("Enviar.", book)
    # (c) merely starts like a rule command (folded prefixes)
    for partial in ("a partir de ahora", "desde ahora", "cada vez que",
                    "from now on", "every time", "whenever", "olvida",
                    "borra las reglas", "forget", "que reglas", "what rules"):
        assert might_be_rule(partial), partial
    # ordinary orders are NOT held back
    assert not might_be_rule("abre firefox", book)
    assert not might_be_rule("busca gatitos en internet")