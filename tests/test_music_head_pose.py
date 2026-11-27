"""Music (Sendspin or media player) raises the head while idle, lowers it after."""

import threading
import types
import unittest

from reachy_mini_hass.audio.audio_player import AudioPlayer
from reachy_mini_hass.audio.local_audio_player import LocalAudioPlayer
from reachy_mini_hass.motion.command_runtime import apply_music_active
from reachy_mini_hass.motion.movement_manager import MovementManager
from reachy_mini_hass.motion.reachy_motion import ReachyMiniMotion
from reachy_mini_hass.motion.state_machine import RobotState


class MusicActivityTests(unittest.TestCase):
    def _player(self, grace=0.0):
        player = AudioPlayer(None)
        player.MUSIC_STOP_GRACE_S = grace
        self.events = []
        self.stopped = threading.Event()

        def record(active):
            self.events.append(active)
            if not active:
                self.stopped.set()

        player.set_music_activity_callback(record)
        return player

    def test_sendspin_start_and_end_reported_once(self):
        player = self._player()
        player._set_sendspin_stream_active(True)
        player._set_sendspin_stream_active(True)
        player._set_sendspin_stream_active(False)
        player._set_sendspin_stream_active(False)

        self.assertTrue(self.stopped.wait(1.0))
        self.assertEqual(self.events, [True, False])

    def test_sendspin_stream_messages(self):
        player = self._player()
        client = object()
        player._sendspin_client = client

        player._on_sendspin_stream_start(client, types.SimpleNamespace(payload=types.SimpleNamespace(player=None)))
        player._on_sendspin_stream_end(client, ["player"])

        self.assertTrue(self.stopped.wait(1.0))
        self.assertEqual(self.events, [True, False])

    def test_wake_word_pause_keeps_music_active(self):
        player = self._player()
        player._set_sendspin_stream_active(True)

        player.pause_sendspin()  # voice assistant ducks the music

        self.assertFalse(self.stopped.wait(0.1))
        self.assertEqual(self.events, [True])

    def test_media_player_url_playback_counts_as_music(self):
        player = self._player()
        player.is_playing = True
        player._playback_activity_changed()
        player.stop()

        self.assertTrue(self.stopped.wait(1.0))
        self.assertEqual(self.events, [True, False])

    def test_gap_between_tracks_does_not_report_a_stop(self):
        player = self._player(grace=0.3)
        player.is_playing = True
        player._playback_activity_changed()
        player.is_playing = False
        player._playback_activity_changed()  # track ended
        player.is_playing = True
        player._playback_activity_changed()  # next track within the grace

        self.assertFalse(self.stopped.wait(0.5))
        self.assertEqual(self.events, [True])

    def test_tts_player_does_not_report_music(self):
        tts = LocalAudioPlayer(None)
        tts.is_playing = True
        tts._playback_activity_changed()  # no-op hook, must not fail

    def test_callback_errors_are_contained(self):
        player = AudioPlayer(None)

        def boom(active):
            raise RuntimeError("motion not ready")

        player.set_music_activity_callback(boom)
        player._set_sendspin_stream_active(True)  # must not raise
        self.assertTrue(player._sendspin_stream_active)


def _manager(*, state=RobotState.IDLE, idle_behavior=False):
    manager = types.SimpleNamespace(
        _music_active=False,
        state=types.SimpleNamespace(robot_state=state),
        commands=[],
        rests=[],
    )
    manager._idle_behavior_enabled = lambda: idle_behavior
    manager._enqueue_command = lambda cmd, payload, label, timeout=0.1: manager.commands.append(payload.name)
    manager.transition_to_idle_rest = lambda duration=2.0: manager.rests.append(duration)
    return manager


class MusicHeadPoseTests(unittest.TestCase):
    def test_music_start_lifts_head_from_deep_sleep(self):
        manager = _manager()
        apply_music_active(manager, True)

        self.assertTrue(manager._music_active)
        self.assertEqual(manager.commands, ["music_lift"])

    def test_music_stop_lowers_head_back_to_rest(self):
        manager = _manager()
        apply_music_active(manager, True)
        apply_music_active(manager, False)

        self.assertFalse(manager._music_active)
        self.assertEqual(manager.rests, [2.0])

    def test_no_motion_during_a_conversation(self):
        manager = _manager(state=RobotState.SPEAKING)
        apply_music_active(manager, True)
        apply_music_active(manager, False)

        self.assertEqual((manager.commands, manager.rests), ([], []))

    def test_raised_idle_mode_is_already_up(self):
        manager = _manager(idle_behavior=True)
        apply_music_active(manager, True)
        apply_music_active(manager, False)

        self.assertEqual((manager.commands, manager.rests), ([], []))

    def test_repeated_state_is_a_no_op(self):
        manager = _manager()
        apply_music_active(manager, True)
        apply_music_active(manager, True)

        self.assertEqual(manager.commands, ["music_lift"])

    def test_rest_pose_not_wanted_while_music_plays(self):
        manager = _manager()
        rest_wanted = MovementManager._rest_pose_wanted
        self.assertTrue(rest_wanted(manager))
        manager._music_active = True
        self.assertFalse(rest_wanted(manager))

    def test_end_of_conversation_stays_up_while_music_plays(self):
        calls = []
        movement = types.SimpleNamespace(
            set_state=lambda state: calls.append(("state", state)),
            get_idle_behavior_enabled=lambda: False,
            is_music_active=lambda: True,
            reset_to_neutral=lambda duration: calls.append(("neutral", duration)),
            transition_to_idle_rest=lambda duration: calls.append(("rest", duration)),
        )
        motion = ReachyMiniMotion.__new__(ReachyMiniMotion)
        motion._movement_manager = movement
        motion._is_speaking = True

        motion.on_idle()

        self.assertIn(("neutral", 2.0), calls)
        self.assertNotIn(("rest", 2.0), calls)


if __name__ == "__main__":
    unittest.main()
