"""The SDK shares one GStreamer pipeline between mic capture and playback:
media.stop_playing() sets it to NULL, cutting the microphone. These tests pin
the app-side rule: mid-session playback stops flush instead (clear_player and
the play_sound playbin) and never stop the shared pipeline.
"""

import types
import unittest
from pathlib import Path

from reachy_mini_hass.audio.audio_player_shared import stop_playback_keep_mic


def _media_with_audio(calls, *, sound=True):
    audio = types.SimpleNamespace(clear_player=lambda: calls.append("clear_player"))
    if sound:
        audio._sound = types.SimpleNamespace(stop=lambda: calls.append("sound.stop"))
    return types.SimpleNamespace(
        audio=audio,
        stop_playing=lambda: calls.append("stop_playing"),
        start_recording=lambda: calls.append("start_recording"),
    )


class StopPlaybackKeepMicTests(unittest.TestCase):
    def test_flushes_without_stopping_the_shared_pipeline(self):
        calls = []
        stop_playback_keep_mic(types.SimpleNamespace(media=_media_with_audio(calls)))

        self.assertEqual(calls, ["clear_player", "sound.stop"])
        self.assertNotIn("stop_playing", calls)

    def test_works_without_sound_playbin(self):
        calls = []
        stop_playback_keep_mic(types.SimpleNamespace(media=_media_with_audio(calls, sound=False)))

        self.assertEqual(calls, ["clear_player"])

    def test_flush_errors_do_not_raise(self):
        def boom():
            raise RuntimeError("no appsrc yet")

        media = _media_with_audio([])
        media.audio.clear_player = boom
        media.audio._sound.stop = boom

        stop_playback_keep_mic(types.SimpleNamespace(media=media))  # must not raise

    def test_old_sdk_falls_back_to_stop_and_rearm(self):
        calls = []
        media = types.SimpleNamespace(
            audio=types.SimpleNamespace(),  # no clear_player
            stop_playing=lambda: calls.append("stop_playing"),
            start_recording=lambda: calls.append("start_recording"),
        )

        stop_playback_keep_mic(types.SimpleNamespace(media=media))

        self.assertEqual(calls, ["stop_playing", "start_recording"])


class NoDirectStopPlayingInPlayersTests(unittest.TestCase):
    """Player code must never call media.stop_playing() directly — that is
    reserved for shutdown/suspend paths where the mic is meant to stop."""

    PLAYER_FILES = (
        "audio_player_playback.py",
        "audio_player_local.py",
        "audio_player_sendspin.py",
        "audio_player.py",
        "local_audio_player.py",
        "audio_player_stream_decoded.py",
        "audio_player_stream_pcm.py",
    )

    def test_players_use_mic_preserving_stop(self):
        for fname in self.PLAYER_FILES:
            path = Path("reachy_mini_hass/audio") / fname
            if not path.exists():
                continue
            content = path.read_text(encoding="utf-8")
            self.assertNotIn("media.stop_playing", content, f"{fname} calls media.stop_playing() directly")


def _fake_robot(calls):
    return types.SimpleNamespace(media=_media_with_audio(calls))


class FlushOnlyWhenPlayingTests(unittest.TestCase):
    """Every play() stops first; flushing an idle player only pauses the shared
    pipeline and logs GStreamer flush warnings, so idle stops must not flush."""

    def test_idle_stop_does_not_flush(self):
        from reachy_mini_hass.audio.local_audio_player import LocalAudioPlayer

        calls = []
        player = LocalAudioPlayer(_fake_robot(calls))
        player.stop()
        player.pause()

        self.assertEqual(calls, [])

    def test_stop_while_playing_flushes(self):
        from reachy_mini_hass.audio.local_audio_player import LocalAudioPlayer

        calls = []
        player = LocalAudioPlayer(_fake_robot(calls))
        player.is_playing = True
        player.stop()

        self.assertEqual(calls, ["clear_player", "sound.stop"])
        self.assertFalse(player.is_playing)

    def test_sendspin_flushes_only_after_it_pushed_audio(self):
        from reachy_mini_hass.audio.audio_player import AudioPlayer

        calls = []
        player = AudioPlayer(_fake_robot(calls))
        player._stop_sendspin_output()  # e.g. the duck on every wake word
        self.assertEqual(calls, [])

        player._sendspin_playback_started = True
        player._stop_sendspin_output()
        self.assertEqual(calls, ["clear_player", "sound.stop"])
        self.assertFalse(player._sendspin_playback_started)


if __name__ == "__main__":
    unittest.main()
