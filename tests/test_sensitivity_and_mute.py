"""Wake/stop word sensitivity scale and persisted media-player mute."""

import types
import unittest

from reachy_mini_hass.entities.entity import MediaPlayerEntity
from reachy_mini_hass.models import SENSITIVITY_SCALE_VERSION, Preferences
from reachy_mini_hass.voice_assistant import VoiceAssistantService, _migrate_sensitivity_scale


class SensitivityCutoffTests(unittest.TestCase):
    cutoff = staticmethod(VoiceAssistantService._sensitivity_cutoff)

    def test_neutral_sensitivity_reproduces_stock_cutoff(self):
        for stock in (0.5, 0.85, 0.97):
            model = types.SimpleNamespace(probability_cutoff=stock)
            self.assertAlmostEqual(self.cutoff(model, 0.5), stock)

    def test_higher_sensitivity_lowers_cutoff(self):
        model = types.SimpleNamespace(probability_cutoff=0.85)
        self.assertAlmostEqual(self.cutoff(model, 0.7), 0.65)
        self.assertAlmostEqual(self.cutoff(model, 0.3), 0.99)  # clamped

    def test_cutoff_is_clamped(self):
        model = types.SimpleNamespace(probability_cutoff=0.5)
        self.assertEqual(self.cutoff(model, 1.0), 0.05)  # 0.0 would fire on silence
        self.assertEqual(self.cutoff(model, 0.0), 0.99)  # 1.0 could never fire


class SensitivityMigrationTests(unittest.TestCase):
    def test_untouched_legacy_default_is_reset_to_neutral(self):
        data = {"wake_word_sensitivity": 0.7, "stop_word_sensitivity": 0.7}
        self.assertTrue(_migrate_sensitivity_scale(data))
        self.assertEqual(data["wake_word_sensitivity"], 0.5)
        self.assertEqual(data["stop_word_sensitivity"], 0.5)
        self.assertEqual(data["sensitivity_scale_version"], SENSITIVITY_SCALE_VERSION)

    def test_user_chosen_legacy_value_is_kept(self):
        data = {"wake_word_sensitivity": 0.9}
        _migrate_sensitivity_scale(data)
        self.assertEqual(data["wake_word_sensitivity"], 0.9)
        self.assertEqual(data["stop_word_sensitivity"], 0.5)

    def test_current_scale_is_left_alone(self):
        data = {"wake_word_sensitivity": 0.7, "sensitivity_scale_version": SENSITIVITY_SCALE_VERSION}
        self.assertFalse(_migrate_sensitivity_scale(data))
        self.assertEqual(data["wake_word_sensitivity"], 0.7)

    def test_fresh_preferences_use_current_scale(self):
        prefs = Preferences()
        self.assertEqual(prefs.wake_word_sensitivity, 0.5)
        self.assertEqual(prefs.sensitivity_scale_version, SENSITIVITY_SCALE_VERSION)


class LoadPreferencesMigrationTests(unittest.TestCase):
    def test_migrated_preferences_are_written_back(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "preferences.json"
            path.write_text(json.dumps({"wake_word_sensitivity": 0.7, "stop_word_sensitivity": 0.7}))

            prefs = VoiceAssistantService._load_preferences(None, path)
            saved = json.loads(path.read_text())

        self.assertEqual(prefs.wake_word_sensitivity, 0.5)
        self.assertEqual(saved["wake_word_sensitivity"], 0.5)
        self.assertEqual(saved["sensitivity_scale_version"], SENSITIVITY_SCALE_VERSION)


class _Player:
    def __init__(self):
        self.volume = None

    def set_volume(self, volume):
        self.volume = volume


class MediaPlayerMuteTests(unittest.TestCase):
    def _make_entity(self):
        prefs = Preferences()
        saved = []
        state = types.SimpleNamespace(preferences=prefs, save_preferences=lambda: saved.append(True))
        entity = MediaPlayerEntity.__new__(MediaPlayerEntity)
        entity.server = types.SimpleNamespace(state=state)
        entity.music_player = _Player()
        entity.announce_player = _Player()
        entity.muted = False
        entity.volume = 0.6
        return entity, prefs, saved

    def test_mute_flag_is_persisted(self):
        entity, prefs, saved = self._make_entity()
        entity._persist_muted(True)
        self.assertTrue(prefs.media_muted)
        self.assertTrue(saved)
        entity._persist_muted(False)
        self.assertFalse(prefs.media_muted)

    def test_volume_change_while_muted_stays_silent(self):
        from aioesphomeapi.api_pb2 import MediaPlayerCommandRequest

        entity, prefs, _ = self._make_entity()
        entity.key = 1
        entity.state = None
        entity.muted = True
        entity.music_player.volume = 0

        list(entity.handle_message(MediaPlayerCommandRequest(key=1, has_volume=True, volume=0.8)))

        self.assertEqual(entity.music_player.volume, 0)
        self.assertIsNone(entity.announce_player.volume)
        self.assertAlmostEqual(entity.volume, 0.8)
        self.assertAlmostEqual(prefs.media_volume, 0.8)


class MediaVolumeIsMusicOnlyTests(unittest.TestCase):
    def test_volume_command_leaves_the_voice_alone(self):
        from aioesphomeapi.api_pb2 import MediaPlayerCommandRequest

        prefs = Preferences()
        state = types.SimpleNamespace(preferences=prefs, save_preferences=lambda: None)
        entity = MediaPlayerEntity.__new__(MediaPlayerEntity)
        entity.server = types.SimpleNamespace(state=state)
        entity.music_player = _Player()
        entity.announce_player = _Player()
        entity.muted = False
        entity.volume = 1.0
        entity.key = 1
        entity.state = None

        list(entity.handle_message(MediaPlayerCommandRequest(key=1, has_volume=True, volume=0.3)))

        self.assertEqual(entity.music_player.volume, 30)
        self.assertIsNone(entity.announce_player.volume)  # TTS player untouched
        self.assertAlmostEqual(prefs.media_volume, 0.3)


if __name__ == "__main__":
    unittest.main()
