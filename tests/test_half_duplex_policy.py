"""The half-duplex policy of a listen session (Task M).

The 5th real session (.session-5.jsonl): the user wears Bluetooth headphones
(Sony WH-1000XM4). Opening the mic (pw-record) switches the headset to the
HFP profile and grows the playback latency, and half-duplex DROPS the mic
while Freefall speaks — the answer window closed before the user even heard
the question. With HEADPHONES there is no echo, so dropping the mic is
pointless: the policy "auto" keeps the mic OPEN when the default PipeWire
sink is a headset, and ON (the safe default against echo) everywhere else or
on any inspection failure. Everything offline: the sink inspection goes
through an injectable runner; no wpctl, no mic, no audio."""
from __future__ import annotations

import asyncio
import json

from freefall.listen import (HALF_DUPLEX_MODES, default_sink_is_headset,
                             mic_gate, resolve_half_duplex)

# The wpctl inspect output of this machine's default sink with the Sony
# WH-1000XM4 connected (the 5th session's evidence): the human-readable
# property lines wireplumber prints.
BLUEZ_SINK = """id 73, type PipeWire:Interface:Node
    api.bluez5.address = "94:DB:56:F7:68:B0"
    api.bluez5.profile = "a2dp-sink"
    device.api = "bluez5"
  * media.class = "Audio/Sink"
    media.name = "WH-1000XM4"
  * node.name = "bluez_output.94_DB_56_F7_68_B0.1"
    node.driver = "true"
"""

# A built-in speaker sink: no bluez name, form-factor "internal" (not worn).
ALSA_SINK = """id 51, type PipeWire:Interface:Node
    device.api = "alsa"
    device.form-factor = "internal"
    media.name = "Built-in Audio"
  * node.name = "alsa_output.pci-0000_00_1f.3.analog-stereo"
"""


def runner_with(text):
    def runner(cmd):
        assert cmd == ["wpctl", "inspect", "@DEFAULT_AUDIO_SINK@"]
        return text
    return runner


def test_a_bluez_sink_is_a_headset():
    assert default_sink_is_headset(runner_with(BLUEZ_SINK)) is True


def test_a_speaker_sink_is_not_a_headset():
    assert default_sink_is_headset(runner_with(ALSA_SINK)) is False


def test_a_worn_form_factor_is_a_headset():
    text = ALSA_SINK.replace('"internal"', '"headphone"')
    assert default_sink_is_headset(runner_with(text)) is True


def test_a_runner_failure_is_not_a_headset():
    def boom(cmd):
        raise FileNotFoundError("wpctl")
    # The inspection retries once after 1 s (Task N); the sleep is injected
    # so the test does not actually wait.
    assert default_sink_is_headset(boom, sleep=lambda _: None) is False


def test_the_json_form_of_the_inspection_is_parsed_too():
    doc = {"props": [{"key": "node.name", "value": "bluez_output.X.Y.1"},
                     {"key": "media.class", "value": "Audio/Sink"}]}
    assert default_sink_is_headset(runner_with(json.dumps(doc))) is True


def test_auto_keeps_the_mic_open_on_headphones_and_on_speakers():
    # bluez sink -> half-duplex OFF (the mic stays open); alsa sink -> ON.
    assert resolve_half_duplex("auto", runner_with(BLUEZ_SINK)) is False
    assert resolve_half_duplex("auto", runner_with(ALSA_SINK)) is True
    # the inspection failed -> the safe default: half-duplex ON.
    def boom(cmd):
        raise OSError("no pipewire")
    assert resolve_half_duplex("auto", boom, sleep=lambda _: None) is True


def test_on_and_off_force_the_policy():
    assert resolve_half_duplex("on", runner_with(BLUEZ_SINK)) is True
    assert resolve_half_duplex("off", runner_with(ALSA_SINK)) is False
    assert HALF_DUPLEX_MODES == ("auto", "on", "off")


def test_half_duplex_off_passes_every_chunk_while_speaking():
    # The wiring run_listen uses: with the policy OFF the source is not
    # wrapped at all — chunks pass even while Freefall speaks (the user
    # answers over the question on headphones); with it ON the gate drops
    # them all.
    async def chunks():
        for i in range(4):
            yield (b"pcm" + bytes([i]), 16000)

    async def drain(gated):
        return [pcm async for pcm, _ in gated]

    speaking = lambda: True  # Freefall speaks the whole time
    passed = asyncio.run(drain(mic_gate(chunks(), speaking, mic_open=False)))
    assert passed == [b"pcm\x00", b"pcm\x01", b"pcm\x02", b"pcm\x03"]
    dropped = asyncio.run(drain(mic_gate(chunks(), speaking, mic_open=True)))
    assert dropped == []