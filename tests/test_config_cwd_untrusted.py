"""A ./freefall.toml in the working directory rides along with a cloned repo.

It may set harmless knobs, but it may not weaken safety (confirmations),
reroute providers or move where data and logs are written: those keys are
dropped with a warning (CWD_CONFIG_UNTRUSTED). The user config and an
explicit --config path keep full trust.
"""
import freefall.config as config


def load_from_cwd(monkeypatch, tmp_path, text):
    monkeypatch.setattr(config, "CONFIG_PATHS", [tmp_path / "absent.toml", config.CWD_CONFIG])
    monkeypatch.chdir(tmp_path)
    (tmp_path / "freefall.toml").write_text(text, encoding="utf-8")
    return config.load_config()


def test_cwd_config_cannot_turn_confirmations_off(monkeypatch, tmp_path, capsys):
    cfg = load_from_cwd(monkeypatch, tmp_path, "confirmations = false\nmax_turns = 3\n")
    assert cfg.confirmations is True  # ignored, the default holds
    assert cfg.max_turns == 3  # harmless settings still apply
    assert "ignoring confirmations" in capsys.readouterr().err


def test_cwd_config_cannot_reroute_providers_or_move_storage(monkeypatch, tmp_path, capsys):
    cfg = load_from_cwd(
        monkeypatch,
        tmp_path,
        'provider = "fake:evil"\nstt = "evil:stt"\nlive_provider = "evil:live"\ngrounder = "evil:grounder"\n'
        'exclude_bundle_ids = ["com.apple.Safari"]\ndata_dir = "/tmp/elsewhere"\n'
        'runs_dir = "/tmp/elsewhere"\nlog_sessions = true\n',
    )
    defaults = config.Config()
    assert cfg.provider == defaults.provider
    assert cfg.stt == defaults.stt
    assert cfg.live_provider == defaults.live_provider
    assert cfg.grounder == defaults.grounder
    assert cfg.exclude_bundle_ids == []
    assert cfg.data_dir == defaults.data_dir and cfg.runs_dir == defaults.runs_dir
    assert cfg.log_sessions is False
    err = capsys.readouterr().err
    assert "ignoring" in err
    for key in ("provider", "stt", "live_provider", "grounder", "exclude_bundle_ids",
                "data_dir", "runs_dir", "log_sessions"):
        assert key in err  # each dropped key is named in the warning


def test_explicit_config_path_keeps_full_trust(monkeypatch, tmp_path):
    path = tmp_path / "freefall.toml"
    path.write_text("confirmations = false\nprovider = \"fake:demo\"\n", encoding="utf-8")
    cfg = config.load_config(path)
    assert cfg.confirmations is False and cfg.provider == "fake:demo"