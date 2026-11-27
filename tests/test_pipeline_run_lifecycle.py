"""A locally stopped session must not leave HA's run open or silence the next one.

Replays the sequence seen on the robot: "stop" during a follow-up turn ended
the session locally while HA's run stayed open; HA's late RUN_END then arrived
after the next wake word's request, switched mic streaming off, and the new
run sat in STT without audio until the 60 s watchdog fired.
"""

import types
import unittest

from aioesphomeapi.api_pb2 import VoiceAssistantRequest
from aioesphomeapi.model import VoiceAssistantEventType as Ev

from reachy_mini_hass.protocol import voice_pipeline


def _make_protocol():
    sent = []
    state = types.SimpleNamespace(
        stop_word=types.SimpleNamespace(id="stop"),
        active_wake_words=set(),
        tts_player=types.SimpleNamespace(stop=lambda: None, is_playing=False),
        preferences=types.SimpleNamespace(thinking_sound_enabled=False),
    )
    protocol = types.SimpleNamespace(
        state=state,
        sent=sent,
        send_messages=sent.extend,
        _pipeline_active=False,
        _ha_run_active=False,
        _is_streaming_audio=False,
        _continue_conversation=False,
        _pending_voice_request=None,
        _timer_finished=False,
        _timer_ring_start=None,
        _tts_url=None,
        _tts_played=False,
        _pipeline_watchdog_timer=None,
    )
    for name in ("_reachy_on_listening", "_reachy_on_thinking", "_reachy_on_speaking", "_reachy_on_idle"):
        setattr(protocol, name, lambda: None)
    protocol.unduck = lambda: None
    protocol.play_tts = lambda: None
    protocol._set_stop_word_active = lambda active: None
    protocol._tts_finished = lambda: setattr(protocol, "_pipeline_active", False)
    return protocol


def _event(protocol, event_type, **data):
    voice_pipeline.handle_voice_event(protocol, event_type, data)


def _request_sent(protocol):
    """What on_wakeup_sound_finished does once the chime ends."""
    protocol._pipeline_active = True
    protocol._is_streaming_audio = True


class PipelineRunLifecycleTests(unittest.TestCase):
    def tearDown(self):
        voice_pipeline.cancel_pipeline_watchdog(self.protocol)

    def test_local_stop_ends_the_open_ha_run(self):
        self.protocol = p = _make_protocol()
        _request_sent(p)
        _event(p, Ev.VOICE_ASSISTANT_RUN_START, url="http://ha/tts")
        _event(p, Ev.VOICE_ASSISTANT_STT_START)

        voice_pipeline.stop(p)

        stops = [m for m in p.sent if isinstance(m, VoiceAssistantRequest) and not m.start]
        self.assertEqual(len(stops), 1)
        self.assertFalse(p._ha_run_active)

    def test_stop_without_open_run_sends_nothing(self):
        self.protocol = p = _make_protocol()
        p._pipeline_active = True  # chime still playing, no run yet

        voice_pipeline.stop(p)

        self.assertEqual(p.sent, [])

    def test_late_run_end_does_not_silence_the_next_run(self):
        self.protocol = p = _make_protocol()
        # Follow-up run is open, user says "stop".
        _request_sent(p)
        _event(p, Ev.VOICE_ASSISTANT_RUN_START, url="http://ha/tts1")
        _event(p, Ev.VOICE_ASSISTANT_STT_START)
        voice_pipeline.stop(p)

        # Next wake word: request sent, THEN HA's late RUN_END for the old run.
        _request_sent(p)
        _event(p, Ev.VOICE_ASSISTANT_RUN_END)
        _event(p, Ev.VOICE_ASSISTANT_RUN_START, url="http://ha/tts2")
        _event(p, Ev.VOICE_ASSISTANT_STT_START)

        self.assertTrue(p._is_streaming_audio, "mic audio must flow to the new run")
        self.assertTrue(p._ha_run_active)

    def test_run_end_and_error_close_the_run(self):
        self.protocol = p = _make_protocol()
        _request_sent(p)
        _event(p, Ev.VOICE_ASSISTANT_RUN_START, url="http://ha/tts")
        _event(p, Ev.VOICE_ASSISTANT_RUN_END)
        self.assertFalse(p._ha_run_active)

        _request_sent(p)
        _event(p, Ev.VOICE_ASSISTANT_RUN_START, url="http://ha/tts")
        _event(p, Ev.VOICE_ASSISTANT_ERROR, code="stt-no-text-recognized")
        self.assertFalse(p._ha_run_active)

        voice_pipeline.stop(p)
        self.assertEqual(p.sent, [])

    def test_watchdog_expiry_ends_the_open_run(self):
        self.protocol = p = _make_protocol()
        _request_sent(p)
        _event(p, Ev.VOICE_ASSISTANT_RUN_START, url="http://ha/tts")

        voice_pipeline._pipeline_watchdog_expired(p)

        stops = [m for m in p.sent if isinstance(m, VoiceAssistantRequest) and not m.start]
        self.assertEqual(len(stops), 1)
        self.assertFalse(p._is_streaming_audio)


if __name__ == "__main__":
    unittest.main()
