"""After a response without follow-up the head goes back down quickly."""

import os
import threading
import types
import unittest
from unittest import mock

from reachy_mini_hass.core.config import Config
from reachy_mini_hass.protocol import satellite


class IdleReturnDelayTests(unittest.TestCase):
    def test_default_delay_only_covers_the_tts_tail(self):
        self.assertEqual(Config.voice.__class__().idle_return_delay, 1.0)

    def test_env_override(self):
        original = Config.voice.idle_return_delay
        try:
            with mock.patch.dict(os.environ, {"REACHY_VOICE_IDLE_RETURN_DELAY": "2.5"}):
                Config.load_from_env()
            self.assertEqual(Config.voice.idle_return_delay, 2.5)
        finally:
            Config.voice.idle_return_delay = original

    def test_scheduled_return_uses_configured_delay(self):
        went_idle = threading.Event()
        protocol = types.SimpleNamespace(_idle_return_timer=None, _reachy_on_idle=went_idle.set)
        original = Config.voice.idle_return_delay
        Config.voice.idle_return_delay = 0.05
        try:
            satellite.VoiceSatelliteProtocol._schedule_delayed_idle_return(protocol)
            self.assertTrue(went_idle.wait(1.0))
        finally:
            Config.voice.idle_return_delay = original


if __name__ == "__main__":
    unittest.main()
