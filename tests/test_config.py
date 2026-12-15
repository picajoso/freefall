

def test_early_done_zero_turns_it_off(tmp_path):
    from freefall.config import load_config

    p = tmp_path / "c.toml"
    p.write_text("early_done = 0\n")
    cfg = load_config(str(p))
    assert cfg.early_done == 0 and (cfg.early_done or None) is None
