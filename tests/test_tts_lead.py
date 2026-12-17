"""The Bluetooth speech warm-up of tools/local-tts/freefall_say.py (Task N).

The 6th real session: Piper ran (speech events of 5.3 s and 2.1 s) but the
Bluetooth transport was (re)acquiring at that very second and the user heard
nothing — a sink resuming from suspend swallows the first words.
FREEFALL_TTS_LEAD_MS writes that much silence in front of the speech in the
WAV (default 300 ms on a bluez_output sink, else 0). Offline: a fake synth
writes a known WAV, a fake runner answers the sink inspection, a fake player
records the pw-play call — no Piper, no playback."""
import importlib.util
import json
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "local-tts" / "freefall_say.py"
RATE = 22050


def load():
    spec = importlib.util.spec_from_file_location("freefall_say_lead", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_synth(w, ms=100):
    """A fake PiperVoice.synthesize_wav: ms of nonzero frames at RATE."""
    w.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
    w.writeframes(b"\x01\x00" * int(RATE * ms / 1000))


def frames_of(path):
    with wave.open(str(path), "rb") as w:
        return w.getparams(), w.readframes(w.getnframes())


def wpctl_runner(text):
    def runner(cmd):
        if cmd[0] == "wpctl":
            return text
        raise AssertionError(f"pw-dump must not run when wpctl answered: {cmd}")
    return runner


BLUEZ = '  * node.name = "bluez_output.94_DB_56_F7_68_B0.1"\n'
ALSA = '  * node.name = "alsa_output.pci-0000_00_1f.3.analog-stereo"\n'


def test_zero_lead_writes_the_speech_alone(tmp_path):
    mod = load()
    path = tmp_path / "out.wav"
    mod.write_wav(path, fake_synth, 0)
    params, frames = frames_of(path)
    assert params.framerate == RATE
    assert len(frames) == int(RATE * 100 / 1000) * 2  # 100 ms, mono 16-bit


def test_the_lead_is_silence_in_front_of_the_speech(tmp_path):
    mod = load()
    path = tmp_path / "out.wav"
    mod.write_wav(path, fake_synth, 250)
    params, frames = frames_of(path)
    lead = int(RATE * 250 / 1000)
    assert len(frames) == (lead + int(RATE * 100 / 1000)) * 2  # 250 + 100 ms
    assert frames[: lead * 2] == b"\x00" * (lead * 2)  # the lead is silence
    assert frames[lead * 2:] == b"\x01\x00" * int(RATE * 100 / 1000)


def test_the_env_wins_over_the_sink_default():
    mod = load()
    runner = wpctl_runner(BLUEZ)
    assert mod.resolve_lead_ms({"FREEFALL_TTS_LEAD_MS": "500"}, runner) == 500
    assert mod.resolve_lead_ms({"FREEFALL_TTS_LEAD_MS": "0"}, runner) == 0
    # a garbage or negative value reads as unset: the sink default decides
    assert mod.resolve_lead_ms({"FREEFALL_TTS_LEAD_MS": "much"}, runner) == 300
    assert mod.resolve_lead_ms({"FREEFALL_TTS_LEAD_MS": "-5"}, runner) == 300


def test_a_bluez_sink_warms_up_and_a_speaker_does_not():
    mod = load()
    assert mod.resolve_lead_ms({}, wpctl_runner(BLUEZ)) == mod.BLUEZ_LEAD_MS == 300
    assert mod.resolve_lead_ms({}, wpctl_runner(ALSA)) == 0


def test_an_unreadable_sink_warms_up_nothing():
    mod = load()

    def boom(cmd):
        raise FileNotFoundError("wpctl")

    assert mod.resolve_lead_ms({}, boom) == 0


def test_pdump_is_the_second_source():
    mod = load()
    doc = [{"info": {"props": {"node.name": "bluez_output.X.Y.1",
                               "media.class": "Audio/Sink"}}}]

    def runner(cmd):
        if cmd[0] == "wpctl":
            raise RuntimeError("wpctl exited 1")
        return json.dumps(doc)

    assert mod.resolve_lead_ms({}, runner) == 300


def test_the_player_hands_the_wav_to_pw_play():
    mod = load()
    seen = []

    def run(cmd):
        seen.append(cmd)
        return type("P", (), {"returncode": 0})()

    assert mod.play("/tmp/x.wav", run=run) == 0
    assert seen == [["pw-play", "/tmp/x.wav"]]