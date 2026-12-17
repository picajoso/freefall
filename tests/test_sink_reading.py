"""The robust startup sink inspection (Task N, build item 3).

The 6th real session dropped the mic on a Bluetooth sink: the startup
decision failed or differed and nothing on the record said why. The reading
now retries the inspection once after 1 s, accepts `pw-dump` as the second
source, and treats a bluez sink in ANY profile (a2dp-sink or
headset-head-unit) as the worn headset — with the reason on the record when
every source failed. Offline: injected runner and sleep, no wpctl, no audio."""
from __future__ import annotations

import json

from freefall.listen import (SINK_RETRY_S, UNPARSABLE_OUTPUT,
                             default_sink_is_headset, read_default_sink,
                             resolve_half_duplex_detail)

BLUEZ_A2DP = ('  * media.class = "Audio/Sink"\n'
              '    api.bluez5.profile = "a2dp-sink"\n'
              '  * node.name = "bluez_output.94_DB_56_F7_68_B0.1"\n')
BLUEZ_HFP = ('    api.bluez5.profile = "headset-head-unit"\n'
             '  * node.name = "bluez_output.94_DB_56_F7_68_B0.2"\n')
SPEAKER = ('    device.form-factor = "internal"\n'
           '  * node.name = "alsa_output.pci-0000_00_1f.3.analog-stereo"\n')


def wpctl(text):
    def runner(cmd):
        assert cmd == ["wpctl", "inspect", "@DEFAULT_AUDIO_SINK@"]
        return text
    return runner


def test_the_inspection_retries_once_after_a_failure():
    calls = []
    slept = []

    def flaky(cmd):
        calls.append(cmd)
        if len(calls) == 1:
            raise FileNotFoundError("wpctl")
        return BLUEZ_A2DP

    reading = read_default_sink(flaky, sleep=slept.append)
    assert reading.headset is True and reading.reason is None
    assert slept == [SINK_RETRY_S]  # exactly one retry, after 1 s
    assert len(calls) == 2  # the retry succeeded: no pw-dump


def test_a_persistent_failure_reports_its_reason():
    def boom(cmd):
        raise OSError("no pipewire")

    reading = read_default_sink(boom, sleep=lambda _: None)
    assert reading.headset is False
    assert reading.node_name == "" and reading.form_factor == ""
    assert "no pipewire" in reading.reason  # the exception text, on the record


def test_pdump_is_the_second_source():
    doc = [{"info": {"props": {"node.name": "bluez_output.X.Y.1",
                               "media.class": "Audio/Sink",
                               "api.bluez5.profile": "headset-head-unit"}}}]

    def runner(cmd):
        if cmd[0] == "wpctl":
            raise RuntimeError("wpctl exited 1")
        assert cmd == ["pw-dump"]
        return json.dumps(doc)

    reading = read_default_sink(runner, sleep=lambda _: None)
    assert reading.headset is True
    assert reading.node_name == "bluez_output.X.Y.1"


def test_a_bluez_sink_in_any_profile_is_a_headset():
    # The HFP profile is what opening the mic does to the headset: a reading
    # in it is still the worn headset (the 6th session read the sink mid-
    # profile-change). The profile alone decides, name prefix included.
    assert default_sink_is_headset(wpctl(BLUEZ_A2DP)) is True
    assert default_sink_is_headset(wpctl(BLUEZ_HFP)) is True
    assert default_sink_is_headset(wpctl(SPEAKER)) is False


def test_unparsable_output_is_a_reason_not_a_crash():
    def runner(cmd):
        if cmd[0] == "wpctl":
            return "not a sink document at all"  # answered, nothing to read
        raise RuntimeError("pw-dump exited 1")

    reading = read_default_sink(runner, sleep=lambda _: None)
    assert reading.headset is False
    # the primary source's reason stands: it answered, it was just useless
    assert reading.reason == UNPARSABLE_OUTPUT


def test_auto_falls_back_to_on_with_the_reason_on_the_record():
    def boom(cmd):
        raise OSError("no pipewire")

    dropped, reading = resolve_half_duplex_detail("auto", boom,
                                                  sleep=lambda _: None)
    assert dropped is True  # the safe default: the mic drops while speaking
    assert "no pipewire" in reading.reason
    # a forced mode ignores the failure but still records the sink facts
    forced, _ = resolve_half_duplex_detail("off", boom, sleep=lambda _: None)
    assert forced is False