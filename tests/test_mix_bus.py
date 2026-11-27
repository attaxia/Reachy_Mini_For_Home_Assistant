"""Music is mixed under a spoken response instead of interleaving with it."""

import unittest

import numpy as np

from reachy_mini_hass.audio.mix_bus import PlaybackMixBus


def _const(value, frames, channels=1):
    return np.full((frames, channels), value, dtype=np.float32)


class PlaybackMixBusTests(unittest.TestCase):
    def test_music_passes_straight_through_without_a_response(self):
        bus = PlaybackMixBus()
        chunk = _const(0.2, 160)

        out = bus.music_chunk(chunk)

        np.testing.assert_array_equal(out, chunk)

    def test_music_is_held_and_mixed_under_the_voice(self):
        bus = PlaybackMixBus()
        bus.voice_chunk(_const(0.0, 10))  # response starts
        self.assertIsNone(bus.music_chunk(_const(0.1, 160)))  # not pushed itself

        mixed = bus.voice_chunk(_const(0.5, 160))

        np.testing.assert_allclose(mixed, 0.6, atol=1e-6)

    def test_voice_takes_exactly_its_own_length_of_music(self):
        bus = PlaybackMixBus()
        bus.voice_chunk(_const(0.0, 1))
        bus.music_chunk(_const(0.1, 100))
        bus.music_chunk(_const(0.2, 100))

        first = bus.voice_chunk(_const(0.0, 150))
        second = bus.voice_chunk(_const(0.0, 150))

        np.testing.assert_allclose(first[:100], 0.1, atol=1e-6)
        np.testing.assert_allclose(first[100:], 0.2, atol=1e-6)
        np.testing.assert_allclose(second[:50], 0.2, atol=1e-6)
        np.testing.assert_allclose(second[50:], 0.0, atol=1e-6)  # music ran out: voice only

    def test_leftover_music_is_pushed_before_the_next_chunk_after_the_response(self):
        bus = PlaybackMixBus()
        bus.voice_chunk(_const(0.0, 1))
        bus.music_chunk(_const(0.1, 80))
        bus.end_voice()

        out = bus.music_chunk(_const(0.3, 40))

        self.assertEqual(len(out), 120)
        np.testing.assert_allclose(out[:80], 0.1, atol=1e-6)
        np.testing.assert_allclose(out[80:], 0.3, atol=1e-6)
        np.testing.assert_array_equal(bus.music_chunk(_const(0.3, 40)), _const(0.3, 40))

    def test_channel_layouts_are_matched_to_the_voice(self):
        bus = PlaybackMixBus()
        bus.voice_chunk(_const(0.0, 1, channels=1))
        stereo = np.column_stack([np.full(50, 0.2), np.full(50, 0.4)]).astype(np.float32)
        bus.music_chunk(stereo)

        mixed = bus.voice_chunk(_const(0.0, 50, channels=1))

        self.assertEqual(mixed.shape, (50, 1))
        np.testing.assert_allclose(mixed, 0.3, atol=1e-6)  # stereo music downmixed

    def test_mix_is_clipped(self):
        bus = PlaybackMixBus()
        bus.voice_chunk(_const(0.0, 1))
        bus.music_chunk(_const(0.8, 10))

        self.assertLessEqual(float(bus.voice_chunk(_const(0.8, 10)).max()), 1.0)

    def test_buffer_is_bounded_when_the_voice_stalls(self):
        bus = PlaybackMixBus(sample_rate=1000)  # 1 s = 1000 frames
        bus.voice_chunk(_const(0.0, 1))
        for _ in range(30):
            bus.music_chunk(_const(0.1, 100))  # 3 s of music, no voice consumption

        self.assertLessEqual(bus._music_frames, 1000)

    def test_one_dimensional_input(self):
        bus = PlaybackMixBus()
        out = bus.music_chunk(np.full(10, 0.1, dtype=np.float32))
        self.assertEqual(out.shape, (10, 1))


class PlayersThroughBusTests(unittest.TestCase):
    """Both real players share one bus; the fake SDK sees one stream, never interleaved."""

    def setUp(self):
        import types

        from reachy_mini_hass.audio.audio_player import AudioPlayer
        from reachy_mini_hass.audio.local_audio_player import LocalAudioPlayer

        self.pushed = []
        media = types.SimpleNamespace(push_audio_sample=lambda a: self.pushed.append(np.array(a)))
        robot = types.SimpleNamespace(media=media)
        self.bus = PlaybackMixBus()
        self.music = AudioPlayer(robot)
        self.voice = LocalAudioPlayer(robot)
        self.music.set_mix_bus(self.bus, "music")
        self.voice.set_mix_bus(self.bus, "voice")

    def test_music_alone_is_pushed_unchanged(self):
        self.assertTrue(self.music._push_audio_float(_const(0.1, 160)))
        self.assertEqual(len(self.pushed), 1)
        np.testing.assert_allclose(self.pushed[0], 0.1, atol=1e-6)

    def test_during_a_response_the_sdk_only_gets_mixed_voice_chunks(self):
        self.voice._push_audio_float(_const(0.5, 160))  # response starts
        for _ in range(5):
            self.assertTrue(self.music._push_audio_float(_const(0.1, 160)))  # held
            self.voice._push_audio_float(_const(0.5, 160))

        self.assertEqual(len(self.pushed), 6)  # 6 voice chunks, no separate music chunks
        for chunk in self.pushed[1:]:
            np.testing.assert_allclose(chunk, 0.6, atol=1e-6)

    def test_music_resumes_directly_after_the_response(self):
        self.voice._push_audio_float(_const(0.5, 160))
        self.music._push_audio_float(_const(0.1, 160))  # held, never consumed
        self.voice._end_voice_mix()  # response finished

        self.music._push_audio_float(_const(0.1, 160))

        self.assertEqual(len(self.pushed[-1]), 320)  # leftover + new chunk, in order
        np.testing.assert_allclose(self.pushed[-1], 0.1, atol=1e-6)

    def test_stopping_the_voice_player_ends_the_mix(self):
        self.voice._push_audio_float(_const(0.5, 160))
        self.voice.stop()

        self.assertFalse(self.bus.voice_active)


if __name__ == "__main__":
    unittest.main()
