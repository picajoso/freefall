"""Tool-call markup tolerance in the line parser (task J, cause 3).

The real log (.session-2.jsonl, turn 14) carries a reply that is pure
tool-call scaffolding instead of command lines:

    <tool_call>
    <function=say "Voy a cerrar las ventanas que quedan, ..."
    </parameter>
    </function>
    </tool_call>

The parser must read the command inside the scaffolding, drop the bare tag
lines, and — above all — never execute anything that does not parse to a
valid command afterwards. Everything offline: the parser is pure text.
"""
from freefall.commands import Command, LineParser, Rejected, parse_all, parse_line

W, H = 1280, 831

# The exact shape of the real log's turn-14 reply.
MARKUP = (
    '<tool_call>\n'
    '<function=say "Voy a cerrar las ventanas que quedan, dejando solo la de YouTube."\n'
    '</parameter>\n'
    '</function>\n'
    '</tool_call>'
)


def test_the_real_log_markup_parses_to_the_say_inside():
    parsed = [p for p in parse_all(MARKUP, width=W, height=H) if isinstance(p, Command)]
    assert [c.verb for c in parsed] == ["say"]
    assert parsed[0].args["text"] == "Voy a cerrar las ventanas que quedan, dejando solo la de YouTube."


def test_function_call_becomes_the_command_in_every_shape():
    # `<function=VERB ARGS` with the closing `>` after the name, after the
    # arguments, or missing entirely (the real log's shape).
    for line in ("<function=click 959 630>", "<function=click>959 630", "<function=click 959 630"):
        p = parse_line(line, width=W, height=H)
        assert isinstance(p, Command), line
        assert (p.verb, p.args["x"], p.args["y"]) == ("click", 959, 630), line


def test_bare_markup_lines_are_dropped_not_executed_not_prose_errors():
    # A line that is only scaffolding is dropped: no Command, no Rejected.
    for line in ("<tool_call>", "</tool_call>", "</function>", "</parameter>", "<function>",
                 "<parameter=query>", "<tool_call> "):
        assert parse_line(line, width=W, height=H) is None, line
    parser = LineParser(width=W, height=H)
    assert parser.feed("<tool_call>\n</tool_call>\n") == []
    # Dropped lines may linger in `prose` (the log's ignored text), but they
    # never become a command or a rejection.
    assert parser.flush() == []


def test_markup_never_bypasses_validation():
    # The converted line goes through the exact same parse_line checks:
    # out-of-bounds is rejected, an unknown function name is prose (never
    # executed), a broken argument is rejected.
    p = parse_line("<function=click 99999 1>", width=W, height=H)
    assert isinstance(p, Rejected) and "outside screenshot" in p.reason
    assert parse_line("<function=delete_everything>", width=W, height=H) is None
    p = parse_line('<function=type "unterminated>', width=W, height=H)
    assert isinstance(p, Rejected)


def test_streamed_markup_line_by_line():
    # The loop feeds the parser in small chunks: the markup reply must still
    # produce exactly the one say command, once.
    parser = LineParser(width=W, height=H)
    out = []
    for i in range(0, len(MARKUP), 7):
        out.extend(parser.feed(MARKUP[i:i + 7]))
    out.extend(parser.flush())
    cmds = [p for p in out if isinstance(p, Command)]
    assert [c.verb for c in cmds] == ["say"]


def test_markup_and_real_lines_mix():
    # A reply that starts with scaffolding and continues with real lines:
    # the commands inside both survive, in order.
    text = MARKUP + "\npress super+w\nclick 10 20\n"
    cmds = [p for p in parse_all(text, width=W, height=H) if isinstance(p, Command)]
    assert [c.verb for c in cmds] == ["say", "press", "click"]


def test_norman_markup_still_parses_on_the_grid():
    # norm1000 space: the conversion happens before the grid validation, so
    # a markup click is converted like any grid line.
    parser = LineParser(width=W, height=H, space="norm1000")
    out = parser.feed("<function=click 500 500>\n") + parser.flush()
    cmds = [p for p in out if isinstance(p, Command)]
    assert len(cmds) == 1
    assert (cmds[0].args["x"], cmds[0].args["y"]) == (640, 415)  # grid -> pixels
