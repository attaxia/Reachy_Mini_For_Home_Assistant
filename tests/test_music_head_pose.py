"""Music (Sendspin or media player) raises the head while idle, lowers it after."""

import threading
import types
import unittest
from unittest import mock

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
        animations=[],
    )
    manager._animation_player = types.SimpleNamespace(
        set_animation=manager.animations.append,
        stop=lambda: manager.animations.append("none"),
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


class MusicAntennaDanceTests(unittest.TestCase):
    def test_antennas_dance_while_music_plays_in_deep_sleep_mode(self):
        manager = _manager()
        apply_music_active(manager, True)
        apply_music_active(manager, False)

        self.assertEqual(manager.animations, ["music", "none"])

    def test_raised_idle_mode_returns_to_breathing(self):
        manager = _manager(idle_behavior=True)
        apply_music_active(manager, True)
        apply_music_active(manager, False)

        self.assertEqual(manager.animations, ["music", "idle"])

    def test_no_animation_change_during_a_conversation(self):
        manager = _manager(state=RobotState.LISTENING)
        apply_music_active(manager, True)

        self.assertEqual(manager.animations, [])

    def test_music_animation_is_defined(self):
        from reachy_mini_hass.motion.animation_player import AnimationPlayer

        self.assertIn("music", AnimationPlayer().available_animations)


def _envelope_manager():
    manager = types.SimpleNamespace(_music_active=True, _music_level=0.0, _music_level_time=0.0, _music_envelope=0.0)
    manager.clock = 100.0
    manager._now = lambda: manager.clock
    return manager


class MusicEnvelopeTests(unittest.TestCase):
    update = staticmethod(MovementManager._update_music_envelope)
    set_level = staticmethod(MovementManager.set_music_level)

    def test_follows_loudness_with_fast_attack(self):
        manager = _envelope_manager()
        self.set_level(manager, 1.0)
        for _ in range(10):  # 0.1 s at 100 Hz
            self.update(manager, 0.01)
        self.assertGreater(manager._music_envelope, 0.6)

    def test_releases_when_audio_stops_arriving(self):
        manager = _envelope_manager()
        self.set_level(manager, 1.0)
        self.update(manager, 0.05)
        manager.clock += 1.0  # paused: no chunks for 1 s
        for _ in range(200):
            self.update(manager, 0.01)
        self.assertLess(manager._music_envelope, 0.05)

    def test_zero_without_music(self):
        manager = _envelope_manager()
        manager._music_active = False
        self.set_level(manager, 1.0)
        self.assertEqual(self.update(manager, 0.01), 0.0)


class MusicLevelTests(unittest.TestCase):
    def _levels(self, player, chunks):
        levels = []
        player.set_music_level_callback(levels.append)
        for chunk in chunks:
            player._audio_pushed(chunk)
        return levels

    def test_level_is_relative_to_recent_peak_so_volume_does_not_matter(self):
        import numpy as np

        loud, quiet = AudioPlayer(None), AudioPlayer(None)
        beat = [np.full(512, 0.5, np.float32), np.full(512, 0.1, np.float32)]
        loud_levels = self._levels(loud, beat * 3)
        quiet_levels = self._levels(quiet, [c * 0.1 for c in beat] * 3)

        for a, b in zip(loud_levels, quiet_levels, strict=True):
            self.assertAlmostEqual(a, b, places=5)
        self.assertAlmostEqual(loud_levels[-2], 1.0, places=2)  # the beat
        self.assertLess(loud_levels[-1], 0.1)  # between beats

    def test_silence_is_zero(self):
        import numpy as np

        levels = self._levels(AudioPlayer(None), [np.full(512, 0.5, np.float32), np.zeros(512, np.float32)])
        self.assertEqual(levels[-1], 0.0)

    def test_tts_player_reports_no_music_level(self):
        LocalAudioPlayer(None)._audio_pushed([0.5] * 10)  # no-op hook, must not fail


class UpdateAnimationGateTests(unittest.TestCase):
    """The control loop used to zero all antenna animation while idle in deep sleep mode."""

    def setUp(self):
        from reachy_mini_hass.motion import animation_player

        # AnimationPlayer runs on the wall clock; drive it with the simulated one.
        self.clock = [0.0]
        patcher = mock.patch.object(animation_player, "time", types.SimpleNamespace(perf_counter=lambda: self.clock[0]))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _manager(self, *, music):
        from reachy_mini_hass.motion.animation_player import AnimationPlayer
        from reachy_mini_hass.motion.state_machine import MovementState

        player = AnimationPlayer()
        player.set_animation("music" if music else "idle")
        m = types.SimpleNamespace(
            state=MovementState(robot_state=RobotState.IDLE),
            _pending_action=None,
            _idle_action_queue=[],
            _idle_action_animation_suppression=0.0,
            _idle_motion_enabled=False,
            _idle_antenna_enabled=False,
            _music_active=music,
            _music_level=1.0,
            _music_envelope=0.0,
            _animation_player=player,
        )
        m.clock = 0.0
        m._now = lambda: m.clock
        m._music_level_time = 0.0
        m._update_music_envelope = lambda dt: MovementManager._update_music_envelope(m, dt)
        return m

    def _run(self, m, seconds=3.0, dt=0.01):
        peak = 0.0
        for _ in range(int(seconds / dt)):
            m.clock += dt
            self.clock[0] = m.clock
            m._music_level_time = m.clock  # audio keeps arriving
            MovementManager._update_animation(m, dt)
            peak = max(peak, abs(m.state.anim_antenna_left))
        return peak

    def test_antennas_move_with_music_in_deep_sleep_idle(self):
        self.assertGreater(self._run(self._manager(music=True)), 0.2)

    def test_antennas_still_without_music_in_deep_sleep_idle(self):
        self.assertEqual(self._run(self._manager(music=False)), 0.0)


if __name__ == "__main__":
    unittest.main()
