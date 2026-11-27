"""Voice pipeline helpers for `VoiceSatelliteProtocol`."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from aioesphomeapi.api_pb2 import VoiceAssistantRequest  # type: ignore[attr-defined]
from aioesphomeapi.model import VoiceAssistantEventType, VoiceAssistantTimerEventType

from ..core.config import Config

if TYPE_CHECKING:
    from aioesphomeapi.api_pb2 import VoiceAssistantTimerEventResponse  # type: ignore[attr-defined]
    from .satellite import VoiceSatelliteProtocol

_LOGGER = logging.getLogger(__name__)
_THINKING_SOUND = Path(__file__).resolve().parent.parent / "sounds" / "processing.wav"


def arm_pipeline_watchdog(protocol: "VoiceSatelliteProtocol", timeout_s: float) -> None:
    """(Re)start the timer that abandons the pipeline if HA stops responding."""
    cancel_pipeline_watchdog(protocol)
    timer = threading.Timer(timeout_s, _pipeline_watchdog_expired, args=[protocol])
    timer.daemon = True
    protocol._pipeline_watchdog_timer = timer
    timer.start()


def cancel_pipeline_watchdog(protocol: "VoiceSatelliteProtocol") -> None:
    if protocol._pipeline_watchdog_timer is not None:
        protocol._pipeline_watchdog_timer.cancel()
        protocol._pipeline_watchdog_timer = None


def end_ha_run(protocol: "VoiceSatelliteProtocol", reason: str) -> None:
    """Ask Home Assistant to end the pipeline run it has open for us, if any.

    Ending a session locally (stop word, watchdog) does not end HA's run: HA
    keeps waiting for mic audio, and its eventual RUN_END lands in the middle
    of the NEXT session. ``VoiceAssistantRequest(start=False)`` is how ESPHome
    devices end a run, so HA closes it right away instead.
    """
    if not getattr(protocol, "_ha_run_active", False):
        return
    protocol._ha_run_active = False
    _LOGGER.info("Ending Home Assistant pipeline run (%s)", reason)
    protocol.send_messages([VoiceAssistantRequest(start=False)])


def _pipeline_watchdog_expired(protocol: "VoiceSatelliteProtocol") -> None:
    protocol._pipeline_watchdog_timer = None
    if not protocol._pipeline_active:
        return
    _LOGGER.warning(
        "Voice pipeline watchdog expired: no event from Home Assistant, abandoning pipeline and returning to idle"
    )
    end_ha_run(protocol, "watchdog")
    protocol._pipeline_active = False
    protocol._is_streaming_audio = False
    protocol._pending_voice_request = None
    protocol._tts_played = False
    protocol._continue_conversation = False
    protocol.unduck()
    protocol._reachy_on_idle()


def handle_voice_event(
    protocol: "VoiceSatelliteProtocol", event_type: VoiceAssistantEventType, data: dict[str, str]
) -> None:
    _LOGGER.info("Voice event: type=%s, data=%s", event_type.name, data)

    if event_type in (
        VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END,
        VoiceAssistantEventType.VOICE_ASSISTANT_ERROR,
    ):
        # Pipeline is over; TTS playback has its own duration watchdog and
        # tts_finished() resets the remaining state.
        cancel_pipeline_watchdog(protocol)
    else:
        arm_pipeline_watchdog(protocol, Config.voice.pipeline_event_timeout)

    if event_type == VoiceAssistantEventType.VOICE_ASSISTANT_RUN_START:
        _LOGGER.info("Voice pipeline run started")
        protocol._pipeline_active = True
        protocol._ha_run_active = True
        # (Re)enable mic streaming for this run (upstream ha-china a6a7bd8):
        # a late RUN_END from a previous run can arrive after our new request
        # and turn streaming off, leaving HA's STT waiting for audio forever.
        protocol._is_streaming_audio = True
        protocol._tts_url = data.get("url")
        protocol._tts_played = False
        protocol._continue_conversation = False
        protocol._run_errored = False
        protocol._reachy_on_listening()
        return

    if event_type == VoiceAssistantEventType.VOICE_ASSISTANT_STT_VAD_END:
        # End of speech - or HA's silence timeout, which sends VAD_END too
        # (without a VAD_START). Stop streaming, but only think once STT_END
        # confirms there is something to process.
        protocol._is_streaming_audio = False
        return

    if event_type == VoiceAssistantEventType.VOICE_ASSISTANT_STT_END:
        protocol._is_streaming_audio = False
        if not data.get("text", "").strip():
            return
        protocol._reachy_on_thinking()
        # Play optional thinking sound
        if protocol.state.preferences.thinking_sound_enabled:
            protocol.state.tts_player.play(str(_THINKING_SOUND))
        return

    if event_type == VoiceAssistantEventType.VOICE_ASSISTANT_INTENT_START:
        _LOGGER.debug("Intent processing started")
        return

    if event_type == VoiceAssistantEventType.VOICE_ASSISTANT_ERROR:
        # E.g. stt-no-text-recognized when a follow-up turn is ignored. The
        # session ends here, completely: the RUN_END that follows must not run
        # tts_finished() too, which would schedule a second idle return
        # (restarting the head-lowering halfway) or, with Continuous
        # Conversation on, start yet another follow-up after every timeout.
        _LOGGER.warning("Voice pipeline error: %s", data)
        protocol._run_errored = True
        protocol._ha_run_active = False
        protocol._pipeline_active = False
        protocol._is_streaming_audio = False
        protocol._tts_played = False
        protocol._continue_conversation = False
        protocol._conversation_id = None
        protocol.state.active_wake_words.discard(protocol.state.stop_word.id)
        protocol._set_stop_word_active(False)
        if protocol.state.tts_player.is_playing:
            protocol.state.tts_player.stop()  # e.g. a thinking sound before an intent error
        protocol.unduck()
        protocol._reachy_on_idle()
        return

    if event_type == VoiceAssistantEventType.VOICE_ASSISTANT_INTENT_PROGRESS:
        if data.get("tts_start_streaming") == "1":
            protocol.play_tts()
        return

    if event_type == VoiceAssistantEventType.VOICE_ASSISTANT_INTENT_END:
        if data.get("continue_conversation") == "1":
            protocol._continue_conversation = True
        return

    if event_type == VoiceAssistantEventType.VOICE_ASSISTANT_TTS_START:
        _LOGGER.debug("TTS_START event received, triggering speaking animation")
        protocol._reachy_on_speaking()
        return

    if event_type == VoiceAssistantEventType.VOICE_ASSISTANT_TTS_END:
        protocol._tts_url = data.get("url")
        protocol.play_tts()
        return

    if event_type == VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END:
        protocol._ha_run_active = False
        protocol._is_streaming_audio = False
        if getattr(protocol, "_run_errored", False):
            protocol._run_errored = False  # session already ended at ERROR
            protocol._tts_played = False
            return
        if not protocol._tts_played:
            protocol._pipeline_active = False
            protocol._tts_finished()
        protocol._tts_played = False


def handle_timer_event(
    protocol: "VoiceSatelliteProtocol",
    event_type: VoiceAssistantTimerEventType,
    msg: "VoiceAssistantTimerEventResponse",
) -> None:
    _LOGGER.debug("Timer event: type=%s", event_type.name)
    if event_type == VoiceAssistantTimerEventType.VOICE_ASSISTANT_TIMER_FINISHED and not protocol._timer_finished:
        protocol.state.active_wake_words.add(protocol.state.stop_word.id)
        protocol._set_stop_word_active(True)
        protocol._timer_finished = True
        protocol._timer_ring_start = time.monotonic()
        protocol.duck()
        protocol._play_timer_finished()
        protocol._reachy_on_timer_finished()


def end_timer_alert(protocol: "VoiceSatelliteProtocol", reason: str) -> None:
    """End a ringing timer alert completely and settle the robot back to idle.

    The alert's shake is built from PendingActions whose untouched targets
    default to neutral, so it lifts the head out of the deep sleep rest pose;
    on_idle() lowers it again (or keeps it up while music plays).
    """
    _LOGGER.info("Timer alert ended (%s)", reason)
    protocol._timer_finished = False
    protocol._timer_ring_start = None
    protocol.state.active_wake_words.discard(protocol.state.stop_word.id)
    protocol._set_stop_word_active(False)
    protocol.unduck()
    protocol.state.tts_player.stop()
    protocol._reachy_on_idle()


def stop(protocol: "VoiceSatelliteProtocol") -> None:
    cancel_pipeline_watchdog(protocol)
    end_ha_run(protocol, "stopped locally")
    protocol._pipeline_active = False
    protocol._is_streaming_audio = False
    protocol._continue_conversation = False
    protocol._pending_voice_request = None
    protocol.state.active_wake_words.discard(protocol.state.stop_word.id)
    protocol._set_stop_word_active(False)

    if protocol._timer_finished:
        end_timer_alert(protocol, "stop word")
    else:
        protocol.state.tts_player.stop()
        _LOGGER.debug("TTS response stopped manually")
        protocol._tts_url = None
        protocol._tts_played = True
        protocol._tts_finished()


def play_tts(protocol: "VoiceSatelliteProtocol") -> None:
    if (not protocol._tts_url) or protocol._tts_played:
        return
    protocol._tts_played = True
    _LOGGER.debug("Playing TTS response: %s", protocol._tts_url)
    protocol.state.active_wake_words.add(protocol.state.stop_word.id)
    protocol._set_stop_word_active(True)
    protocol.state.tts_player.play(protocol._tts_url, done_callback=protocol._tts_finished)


def duck(protocol: "VoiceSatelliteProtocol") -> None:
    _LOGGER.debug("Ducking music")
    protocol.state.music_player.duck()
    protocol.state.music_player.pause_sendspin()


def unduck(protocol: "VoiceSatelliteProtocol") -> None:
    _LOGGER.debug("Unducking music")
    protocol.state.music_player.unduck()
    protocol.state.music_player.resume_sendspin()


def play_timer_finished(protocol: "VoiceSatelliteProtocol") -> None:
    if not protocol._timer_finished:
        protocol._timer_ring_start = None
        protocol.unduck()
        return

    if protocol._timer_ring_start is not None:
        elapsed = time.monotonic() - protocol._timer_ring_start
        if elapsed >= protocol.state.timer_max_ring_seconds:
            end_timer_alert(protocol, f"auto-stopped after {elapsed:.0f} s")
            return

    protocol.state.tts_player.play(
        protocol.state.timer_finished_sound,
        done_callback=lambda: threading.Timer(1.0, protocol._play_timer_finished).start(),
    )
