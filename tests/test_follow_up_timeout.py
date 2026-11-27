"""An ignored follow-up turn ends quietly: no thinking sound, one smooth return to idle."""

import types
import unittest

from aioesphomeapi.model import VoiceAssistantEventType as Ev

from reachy_mini_hass.protocol import voice_pipeline


def _make_protocol(*, continuous=False):
    log = []
    tts_player = types.SimpleNamespace(is_playing=False)

    def play(url, *args, **kwargs):
        log.append(("sound", url.rsplit("/", 1)[-1]))
        tts_player.is_playing = True

    tts_player.play = play
    tts_player.stop = lambda: log.append(("tts_stop", None))
    state = types.SimpleNamespace(
        stop_word=types.SimpleNamespace(id="stop"),
        active_wake_words={"stop"},
        tts_player=tts_player,
        preferences=types.SimpleNamespace(thinking_sound_enabled=True, continuous_conversation=continuous),
    )
    protocol = types.SimpleNamespace(
        state=state,
        log=log,
        send_messages=lambda msgs: None,
        _pipeline_active=True,
        _ha_run_active=False,
        _run_errored=False,
        _is_streaming_audio=True,
        _continue_conversation=False,
        _conversation_id="conv",
        _pending_voice_request=None,
        _timer_finished=False,
        _tts_url=None,
        _tts_played=False,
        _pipeline_watchdog_timer=None,
    )
    protocol._reachy_on_listening = lambda: log.append(("pose", "listening"))
    protocol._reachy_on_thinking = lambda: log.append(("pose", "thinking"))
    protocol._reachy_on_speaking = lambda: log.append(("pose", "speaking"))
    protocol._reachy_on_idle = lambda: log.append(("pose", "idle"))
    protocol._tts_finished = lambda: log.append(("tts_finished", None))
    protocol._set_stop_word_active = lambda active: None
    protocol.unduck = lambda: None
    protocol.play_tts = lambda: None
    return protocol


def _event(protocol, event_type, **data):
    voice_pipeline.handle_voice_event(protocol, event_type, data)


class FollowUpTimeoutTests(unittest.TestCase):
    def tearDown(self):
        voice_pipeline.cancel_pipeline_watchdog(self.protocol)

    def _silent_follow_up(self, p):
        """The exact sequence HA sent when a follow-up turn was ignored."""
        _event(p, Ev.VOICE_ASSISTANT_RUN_START, url="http://ha/tts")
        _event(p, Ev.VOICE_ASSISTANT_STT_START)
        _event(p, Ev.VOICE_ASSISTANT_STT_VAD_END)  # 15 s silence timeout
        _event(p, Ev.VOICE_ASSISTANT_ERROR, code="stt-no-text-recognized")
        _event(p, Ev.VOICE_ASSISTANT_RUN_END)

    def test_timeout_plays_no_thinking_sound_or_pose(self):
        self.protocol = p = _make_protocol()
        self._silent_follow_up(p)

        self.assertNotIn(("sound", "processing.wav"), p.log)
        self.assertNotIn(("pose", "thinking"), p.log)

    def test_timeout_returns_to_idle_exactly_once(self):
        self.protocol = p = _make_protocol()
        self._silent_follow_up(p)

        self.assertEqual(p.log.count(("pose", "idle")), 1)
        self.assertNotIn(("tts_finished", None), p.log)  # no second, delayed idle return
        self.assertFalse(p._pipeline_active)
        self.assertIsNone(p._conversation_id)
        self.assertNotIn("stop", p.state.active_wake_words)

    def test_continuous_mode_does_not_loop_on_timeouts(self):
        self.protocol = p = _make_protocol(continuous=True)
        self._silent_follow_up(p)

        # tts_finished() is what would start the next follow-up turn
        self.assertNotIn(("tts_finished", None), p.log)

    def test_recognized_speech_still_thinks(self):
        self.protocol = p = _make_protocol()
        _event(p, Ev.VOICE_ASSISTANT_RUN_START, url="http://ha/tts")
        _event(p, Ev.VOICE_ASSISTANT_STT_VAD_START)
        _event(p, Ev.VOICE_ASSISTANT_STT_VAD_END)
        self.assertNotIn(("pose", "thinking"), p.log)  # not yet: wait for the text

        _event(p, Ev.VOICE_ASSISTANT_STT_END, text="What's the temperature outside?")

        self.assertIn(("pose", "thinking"), p.log)
        self.assertIn(("sound", "processing.wav"), p.log)
        self.assertFalse(p._is_streaming_audio)

    def test_intent_error_stops_a_playing_thinking_sound(self):
        self.protocol = p = _make_protocol()
        _event(p, Ev.VOICE_ASSISTANT_RUN_START, url="http://ha/tts")
        _event(p, Ev.VOICE_ASSISTANT_STT_END, text="Turn on the moon")
        _event(p, Ev.VOICE_ASSISTANT_ERROR, code="intent-failed")

        self.assertIn(("tts_stop", None), p.log)

    def test_normal_run_end_still_finishes_the_session(self):
        self.protocol = p = _make_protocol()
        _event(p, Ev.VOICE_ASSISTANT_RUN_START, url="http://ha/tts")
        _event(p, Ev.VOICE_ASSISTANT_RUN_END)  # e.g. no TTS to play

        self.assertIn(("tts_finished", None), p.log)


if __name__ == "__main__":
    unittest.main()
