"""The stop-word model must not fire on stale state when detection resumes.

Stop-word inference only runs while there is something to interrupt, so the
streaming model's state freezes in between. After a detection that frozen
state used to re-fire "stop" on the first inference of the next session,
cancelling every new voice request in a loop.
"""

import types
import unittest

from reachy_mini_hass.voice_assistant import AudioProcessingContext, VoiceAssistantService


class _StatefulStopModel:
    """Mimics pymicro_wakeword: the probability depends on remembered state until reset()."""

    probability_cutoff = 0.5

    def __init__(self):
        self.stale_prob = 0.0
        self.resets = 0
        self.fed = 0
        self.id = "stop"

    def process_streaming_prob(self, features):
        self.fed += 1
        if features == "stop":
            self.stale_prob = 0.9
        return self.stale_prob

    def reset(self):
        self.resets += 1
        self.stale_prob = 0.0


def _make_service():
    service = VoiceAssistantService.__new__(VoiceAssistantService)
    satellite = types.SimpleNamespace(
        _pipeline_active=False,
        _timer_finished=False,
        is_streaming_audio=False,
        stops=0,
    )

    def stop():
        satellite.stops += 1
        satellite._pipeline_active = False

    satellite.stop = stop
    service._state = types.SimpleNamespace(
        stop_word=_StatefulStopModel(),
        satellite=satellite,
        tts_player=types.SimpleNamespace(is_playing=False),
        active_wake_words=set(),
        preferences=types.SimpleNamespace(stop_word_sensitivity=0.5),
        is_muted=False,
    )
    service._process_features = lambda ctx, chunk: None
    service._detect_wake_words = lambda ctx: None
    return service


def _chunk(service, ctx, features):
    ctx.micro_inputs = [features]
    service._process_audio_chunk(ctx, b"")


class StopWordResetTests(unittest.TestCase):
    def test_detection_does_not_cancel_the_next_session(self):
        service = _make_service()
        sat = service._state.satellite
        ctx = AudioProcessingContext()

        # Session 1: the user says "stop" during a response.
        sat._pipeline_active = True
        _chunk(service, ctx, "stop")
        self.assertEqual(sat.stops, 1)

        # Idle: the model is not fed, so its state would freeze here.
        _chunk(service, ctx, "silence")

        # Session 2: a new wake word. The first chunk must NOT re-fire "stop".
        sat._pipeline_active = True
        _chunk(service, ctx, "silence")
        _chunk(service, ctx, "silence")
        self.assertEqual(sat.stops, 1)
        self.assertTrue(sat._pipeline_active)

    def test_model_is_not_fed_or_reset_while_idle(self):
        service = _make_service()
        model = service._state.stop_word
        ctx = AudioProcessingContext()

        for _ in range(5):
            _chunk(service, ctx, "silence")

        self.assertEqual(model.fed, 0)
        self.assertEqual(model.resets, 0)

    def test_reset_once_per_activation_not_per_chunk(self):
        service = _make_service()
        model = service._state.stop_word
        sat = service._state.satellite
        ctx = AudioProcessingContext()

        sat._pipeline_active = True
        for _ in range(10):
            _chunk(service, ctx, "silence")
        self.assertEqual(model.resets, 1)
        self.assertEqual(model.fed, 10)

        sat._pipeline_active = False
        _chunk(service, ctx, "silence")
        sat._pipeline_active = True
        _chunk(service, ctx, "silence")
        self.assertEqual(model.resets, 2)

    def test_model_is_reset_right_after_a_detection(self):
        service = _make_service()
        model = service._state.stop_word
        sat = service._state.satellite
        service._state.tts_player.is_playing = True  # context stays active after stop()
        ctx = AudioProcessingContext()

        _chunk(service, ctx, "stop")
        _chunk(service, ctx, "silence")

        self.assertEqual(sat.stops, 1)
        self.assertEqual(model.stale_prob, 0.0)


if __name__ == "__main__":
    unittest.main()
