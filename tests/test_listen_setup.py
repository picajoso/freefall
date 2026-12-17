"""The listen_setup record of a session (Task N, build item 2).

The 6th real session dropped the mic on a Bluetooth sink and nothing on the
record said why. log_listen_setup now writes a `listen_setup` telemetry
event — lang, wake, the mic source (FREEFALL_MIC_SOURCE or "default"), the
default sink's node.name + form-factor, the half-duplex mode and the
decision, and the reason when "auto" fell back to the safe default — and the
decision line carries that reason when it fell back. Offline: injected
runner and sleep, a recording tele, no wpctl, no mic."""
from __future__ import annotations

from freefall.listen import log_listen_setup

BLUEZ = ('    api.bluez5.profile = "a2dp-sink"\n'
         '  * node.name = "bluez_output.94_DB_56_F7_68_B0.1"\n')
SPEAKER = ('    device.form-factor = "internal"\n'
           '  * node.name = "alsa_output.pci-0000_00_1f.3.analog-stereo"\n')


class RecordingTele:
    def __init__(self):
        self.events = []

    def event(self, type_, **fields):
        self.events.append((type_, fields))


def wpctl(text):
    def runner(cmd):
        assert cmd == ["wpctl", "inspect", "@DEFAULT_AUDIO_SINK@"]
        return text
    return runner


def test_the_headset_case_opens_the_mic_and_records_the_setup(monkeypatch):
    monkeypatch.delenv("FREEFALL_MIC_SOURCE", raising=False)
    tele, lines = RecordingTele(), []
    mic_open, reading = log_listen_setup("es", "freefall", "auto", lines.append,
                                         tele, runner=wpctl(BLUEZ),
                                         sleep=lambda _: None)
    assert mic_open is True  # the user wears headphones: no echo
    kind, fields = tele.events[0]
    assert kind == "listen_setup"
    assert fields["lang"] == "es" and fields["wake"] == "freefall"
    assert fields["mic"] == "default"  # no FREEFALL_MIC_SOURCE in the test env
    assert fields["sink_node"] == "bluez_output.94_DB_56_F7_68_B0.1"
    assert fields["half_duplex"] == "auto" and fields["mic_open"] is True
    assert "fallback_reason" not in fields  # the inspection worked
    assert lines == ["micro siempre abierto (auriculares)"]


def test_the_speaker_case_closes_the_mic_and_records_the_setup(monkeypatch):
    monkeypatch.setenv("FREEFALL_MIC_SOURCE", "alsa_input.pci-0000_00_1f.3.analog-stereo")
    tele, lines = RecordingTele(), []
    mic_open, _ = log_listen_setup("en", "", "auto", lines.append, tele,
                                   runner=wpctl(SPEAKER), sleep=lambda _: None)
    assert mic_open is False
    kind, fields = tele.events[0]
    assert kind == "listen_setup"
    assert fields["mic"] == "alsa_input.pci-0000_00_1f.3.analog-stereo"
    assert fields["sink_node"] == "alsa_output.pci-0000_00_1f.3.analog-stereo"
    assert fields["sink_form_factor"] == "internal"
    assert lines == ["mic muted while I speak (speakers)"]


def test_a_fell_back_decision_records_and_prints_the_reason():
    def boom(cmd):
        raise OSError("no pipewire")

    tele, lines = RecordingTele(), []
    mic_open, _ = log_listen_setup("es", "freefall", "auto", lines.append,
                                   tele, runner=boom, sleep=lambda _: None)
    assert mic_open is False  # the safe default: the mic drops while speaking
    kind, fields = tele.events[0]
    assert kind == "listen_setup"
    assert fields["half_duplex"] == "auto" and fields["mic_open"] is False
    assert "no pipewire" in fields["fallback_reason"]
    assert lines == ["micro silenciado mientras hablo (no pude leer el sink: OSError: no pipewire)"]


def test_a_forced_mode_never_claims_a_fallback():
    # "on" forces the policy even on a headset sink: the decision is the
    # mode's, not a fallback — the record must not say otherwise.
    tele, lines = RecordingTele(), []
    mic_open, _ = log_listen_setup("en", "", "on", lines.append, tele,
                                   runner=wpctl(BLUEZ), sleep=lambda _: None)
    assert mic_open is False
    kind, fields = tele.events[0]
    assert fields["half_duplex"] == "on"
    assert "fallback_reason" not in fields
    assert lines == ["mic muted while I speak (speakers)"]


def test_an_unknown_mode_reads_as_auto():
    tele, lines = RecordingTele(), []
    log_listen_setup("es", "", "sleepy", lines.append, tele,
                     runner=wpctl(SPEAKER), sleep=lambda _: None)
    kind, fields = tele.events[0]
    assert fields["half_duplex"] == "auto"


def test_no_tele_is_still_a_printed_decision():
    lines = []
    mic_open, reading = log_listen_setup("es", "freefall", "auto",
                                         lines.append, None,
                                         runner=wpctl(BLUEZ),
                                         sleep=lambda _: None)
    assert mic_open is True
    assert reading.node_name == "bluez_output.94_DB_56_F7_68_B0.1"
    assert lines == ["micro siempre abierto (auriculares)"]