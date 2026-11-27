"""Bundled sounds follow the same (media player) volume as the voice."""

import tempfile
import types
import unittest
from pathlib import Path

from reachy_mini_hass.audio.local_audio_player import LocalAudioPlayer


class BundledSoundVolumeTests(unittest.TestCase):
    def _player(self):
        played_via_sdk = []
        media = types.SimpleNamespace(play_sound=played_via_sdk.append)
        player = LocalAudioPlayer(types.SimpleNamespace(media=media))
        self.cached = []
        player._play_cached_audio = lambda data, ctype, source_url="": self.cached.append((len(data), ctype)) or True
        return player, played_via_sdk

    def _sound(self, suffix, payload=b"RIFF0000WAVEdata"):
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(payload)
        self.addCleanup(Path(tmp.name).unlink)
        return tmp.name

    def test_local_sounds_go_through_the_volume_scaled_push_path(self):
        player, via_sdk = self._player()
        for suffix, ctype in ((".flac", "audio/flac"), (".wav", "audio/wav"), (".mp3", "audio/mpeg")):
            player._play_file(self._sound(suffix))
            self.assertEqual(self.cached[-1][1], ctype)
        self.assertEqual(via_sdk, [])  # never the volume-unaware SDK play_sound

    def test_falls_back_to_sdk_play_sound_if_decoding_fails(self):
        player, via_sdk = self._player()
        player._play_cached_audio = lambda data, ctype, source_url="": False
        player._play_local_file = via_sdk.append

        path = self._sound(".wav")
        player._play_file(path)

        self.assertEqual(via_sdk, [path])

    def test_missing_file_does_not_raise(self):
        player, _ = self._player()
        player._play_local_file = lambda path: None
        player._play_file("/nonexistent/chime.flac")  # must not raise


if __name__ == "__main__":
    unittest.main()
