"""Slow media-lifecycle work runs off the event loop, in submission order."""

import threading
import time
import unittest
from queue import SimpleQueue

from reachy_mini_hass.voice_assistant import VoiceAssistantService


def _make_service():
    service = VoiceAssistantService.__new__(VoiceAssistantService)
    service._media_tasks = SimpleQueue()
    service._media_worker = None
    service._media_worker_lock = threading.Lock()
    service._running = True
    service._state = None
    service._robot_services_paused = threading.Event()
    service._robot_services_resumed = threading.Event()
    service._clear_audio_buffer = lambda: None
    service._camera_server = None
    service._motion = None
    return service


class MediaLifecycleTests(unittest.TestCase):
    def test_slow_media_work_does_not_block_caller(self):
        service = _make_service()
        release = threading.Event()
        service._suspend_media_heavy = lambda: release.wait(5)

        start = time.monotonic()
        service._suspend_voice_services(reason="test")
        elapsed = time.monotonic() - start
        release.set()

        self.assertLess(elapsed, 0.5)
        self.assertTrue(service._robot_services_paused.is_set())

    def test_rapid_toggles_run_in_submission_order(self):
        service = _make_service()
        order = []
        done = threading.Event()

        def suspend():
            time.sleep(0.02)  # give a racing later task every chance to overtake
            order.append("suspend")

        def resume():
            order.append("resume")
            if len(order) == 6:
                done.set()

        service._suspend_media_heavy = suspend
        service._resume_media_heavy = resume
        service._resume_satellite = lambda: None
        for _ in range(3):
            service._suspend_voice_services(reason="mute")
            service._resume_voice_services(reason="mute")

        self.assertTrue(done.wait(5))
        self.assertEqual(order, ["suspend", "resume"] * 3)
        self.assertEqual(order[-1], "resume")

    def test_resume_after_stop_does_not_restart_media(self):
        service = _make_service()
        started = []
        service._start_media_system = lambda: started.append(True)
        service._set_audio_players_suspended = lambda suspended: None
        service._running = False

        service._resume_media_heavy()

        self.assertEqual(started, [])


if __name__ == "__main__":
    unittest.main()
