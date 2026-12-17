

def test_early_done_zero_turns_it_off(tmp_path):
    from freefall.config import load_config

    p = tmp_path / "c.toml"
    p.write_text("early_done = 0\n")
    cfg = load_config(str(p))
    assert cfg.early_done == 0 and (cfg.early_done or None) is None


def test_listen_early_intent_is_off_by_default(tmp_path):
    # The listen robustness spec: orders start from the FINAL utterance —
    # early intent (acting on a partial) is opt-in.
    from freefall.config import Config, load_config

    assert Config().listen_early_intent is False
    p = tmp_path / "c.toml"
    p.write_text("listen_early_intent = true\n")
    assert load_config(str(p)).listen_early_intent is True
