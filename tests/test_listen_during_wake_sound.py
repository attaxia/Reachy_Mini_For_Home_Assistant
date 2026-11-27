"""Wake word + command as one sentence: stream while the wake chime plays."""

import types
import unittest

from aioesphomeapi.api_pb2 import VoiceAssistantRequest

from reachy_mini_hass.models import Preferences
from reachy_mini_hass.protocol import session_flow, voice_pipeline


def _make_protocol(*, listen_during_wake_sound):
    log = []

    def play(url, done_callback=None):
        log.append(("chime", url))
        protocol.chime_done = done_callback

    prefs = Preferences(listen_during_wake_sound=listen_during_wake_sound)
    state = types.SimpleNamespace(
        preferences=prefs,
        tts_player=types.SimpleNamespace(play=play),
        wakeup_sound="/sounds/wake_word_triggered.flac",
        is_muted=False,
    )
    protocol = types.SimpleNamespace(
        state=state,
        log=log,
        chime_done=None,
        send_messages=lambda msgs: log.extend(("request", m.wake_word_phrase) for m in msgs),
        _pending_voice_request=None,
        _is_streaming_audio=False,
        _pipeline_watchdog_timer=None,
        _conversation_id="conv-1",
        _last_conversation_time=0.0,
        _conversation_timeout=1e12,
        _continue_conversation_timer=None,
        _reachy_on_listening=lambda: log.append(("listening", None)),
    )
    return protocol


class ListenDuringWakeSoundTests(unittest.TestCase):
    def tearDown(self):
        voice_pipeline.cancel_pipeline_watchdog(self.protocol)

    def test_default_is_on(self):
        self.protocol = types.SimpleNamespace(_pipeline_watchdog_timer=None)
        self.assertTrue(Preferences().listen_during_wake_sound)

    def test_on_request_and_streaming_start_before_the_chime(self):
        self.protocol = p = _make_protocol(listen_during_wake_sound=True)

        session_flow.begin_listening(p, wake_word_phrase="Okay Nabu", conversation_id="c")

        self.assertEqual(p.log[0], ("request", "Okay Nabu"))
        self.assertEqual(p.log[1][0], "chime")
        self.assertTrue(p._is_streaming_audio)

        # When the chime ends nothing is sent a second time.
        p.chime_done()
        self.assertEqual([e for e in p.log if e[0] == "request"], [("request", "Okay Nabu")])

    def test_off_request_waits_for_the_chime(self):
        self.protocol = p = _make_protocol(listen_during_wake_sound=False)

        session_flow.begin_listening(p, wake_word_phrase="Okay Nabu", conversation_id="c")

        self.assertEqual([e[0] for e in p.log], ["chime"])
        self.assertFalse(p._is_streaming_audio)

        p.chime_done()
        self.assertEqual(p.log[-1], ("request", "Okay Nabu"))
        self.assertTrue(p._is_streaming_audio)

    def test_follow_up_turn_also_streams_during_the_chime(self):
        self.protocol = p = _make_protocol(listen_during_wake_sound=True)

        session_flow._start_continued_conversation(p)

        kinds = [e[0] for e in p.log]
        self.assertEqual(kinds[:3], ["listening", "request", "chime"])
        self.assertTrue(p._is_streaming_audio)

    def test_request_is_a_start_request(self):
        self.protocol = p = _make_protocol(listen_during_wake_sound=True)
        sent = []
        p.send_messages = sent.extend

        session_flow.begin_listening(p, wake_word_phrase="Okay Nabu", conversation_id="conv-9")

        self.assertIsInstance(sent[0], VoiceAssistantRequest)
        self.assertTrue(sent[0].start)
        self.assertEqual(sent[0].conversation_id, "conv-9")


if __name__ == "__main__":
    unittest.main()
