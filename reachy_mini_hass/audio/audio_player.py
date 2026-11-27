"""Audio player facade for Reachy Mini audio playback."""

from __future__ import annotations

import asyncio
import threading
from collections import deque
from typing import TYPE_CHECKING

import numpy as np

from .audio_player_playback import AudioPlayerPlaybackMixin
from .audio_player_sendspin import AudioFormat, AudioPlayerSendspinMixin, ClientListener, SendspinClient
from .audio_player_shared import _LOGGER, get_stable_client_id

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..protocol.zeroconf import SendspinDiscovery


class AudioPlayer(AudioPlayerSendspinMixin, AudioPlayerPlaybackMixin):
    """Audio player using Reachy Mini's media system with automatic Sendspin support."""

    def __init__(self, reachy_mini=None, gstreamer_lock=None) -> None:
        self.reachy_mini = reachy_mini
        self._gstreamer_lock = gstreamer_lock if gstreamer_lock is not None else threading.Lock()
        self.is_playing = False
        self._playlist: list[str] = []
        self._done_callback: Callable[[], None] | None = None
        self._done_callback_lock = threading.Lock()
        self._duck_volume: float = 0.5
        self._unduck_volume: float = 1.0
        self._current_volume: float = 1.0
        self._stop_flag = threading.Event()
        self._playback_thread: threading.Thread | None = None

        self._sendspin_client_id = get_stable_client_id()
        self._sendspin_client: SendspinClient | None = None
        self._sendspin_listener: ClientListener | None = None
        self._sendspin_enabled = False
        self._sendspin_url: str | None = None
        self._sendspin_discovery: SendspinDiscovery | None = None
        self._sendspin_unsubscribers: list[Callable] = []
        self._sendspin_connect_lock: asyncio.Lock | None = None
        self._sendspin_audio_format: AudioFormat | None = None
        self._sendspin_playback_started = False
        self._sendspin_stream_active = False
        self._sendspin_paused = False
        self._sendspin_remote_volume = 100
        self._sendspin_muted = False
        self._sendspin_queue = deque()
        self._sendspin_queue_bytes = 0
        self._sendspin_queue_lock = threading.Lock()
        self._sendspin_queue_event = threading.Event()
        self._sendspin_queue_stop = threading.Event()
        self._sendspin_queue_thread: threading.Thread | None = None
        self._logged_resample = False
        self._last_sendspin_overflow_log = 0.0
        self._http_host_override: str | None = None

        # Sendspin metadata
        self._sendspin_metadata_title: str | None = None
        self._sendspin_metadata_artist: str | None = None
        self._sendspin_metadata_album: str | None = None
        self._sendspin_metadata_callback: Callable[[], None] | None = None
        # Music activity (Sendspin stream or media-player URL playback),
        # reported to _music_activity_callback; see _update_music_activity
        self._music_activity_callback: Callable[[bool], None] | None = None
        self._url_music_playing = False
        self._music_reported_active = False
        self._music_stop_timer: threading.Timer | None = None
        self._music_activity_lock = threading.Lock()
        # Loudness of pushed music, reported to _music_level_callback
        self._music_level_callback: Callable[[float], None] | None = None
        self._music_peak_rms = 0.0

    # Report "stopped" only after this long without music, so the head does
    # not bob between tracks or while an announcement briefly pauses music.
    MUSIC_STOP_GRACE_S = 3.0

    def set_music_activity_callback(self, callback: Callable[[bool], None] | None) -> None:
        """Register a callback told when music starts (True) and stops (False)."""
        self._music_activity_callback = callback

    def set_music_level_callback(self, callback: Callable[[float], None] | None) -> None:
        """Register a callback receiving the loudness (0..1) of each pushed music chunk."""
        self._music_level_callback = callback

    # Peak follower decay per chunk (~20-50 chunks/s): adapts within seconds
    # to the track/volume, so only the music's own dynamics move the antennas.
    MUSIC_PEAK_DECAY = 0.995
    MUSIC_SILENCE_RMS = 1e-4

    def _audio_pushed(self, audio_float) -> None:
        callback = self._music_level_callback
        if callback is None:
            return
        try:
            rms = float(np.sqrt(np.mean(np.square(audio_float, dtype=np.float64))))
        except Exception:
            return
        self._music_peak_rms = max(rms, self._music_peak_rms * self.MUSIC_PEAK_DECAY)
        if rms < self.MUSIC_SILENCE_RMS or self._music_peak_rms <= 0.0:
            level = 0.0
        else:
            # Relative to the recent peak, squared to accentuate beats
            level = min(1.0, rms / self._music_peak_rms) ** 2
        try:
            callback(level)
        except Exception:
            _LOGGER.debug("Error in music level callback", exc_info=True)

    def _playback_activity_changed(self) -> None:
        # This player only plays music (TTS and announcements use the TTS player).
        self._url_music_playing = self.is_playing
        self._update_music_activity()

    def _update_music_activity(self) -> None:
        """Combine Sendspin and URL playback; report starts at once, stops after a grace period."""
        active = self._sendspin_stream_active or self._url_music_playing
        report_start = False
        with self._music_activity_lock:
            if active:
                if self._music_stop_timer is not None:
                    self._music_stop_timer.cancel()
                    self._music_stop_timer = None
                if not self._music_reported_active:
                    self._music_reported_active = True
                    report_start = True
            elif self._music_reported_active and self._music_stop_timer is None:
                self._music_stop_timer = threading.Timer(self.MUSIC_STOP_GRACE_S, self._report_music_stopped)
                self._music_stop_timer.daemon = True
                self._music_stop_timer.start()
        if report_start:
            self._report_music_activity(True)

    def _report_music_stopped(self) -> None:
        with self._music_activity_lock:
            self._music_stop_timer = None
            still_idle = not (self._sendspin_stream_active or self._url_music_playing)
            if not (still_idle and self._music_reported_active):
                return
            self._music_reported_active = False
        self._report_music_activity(False)

    def _report_music_activity(self, active: bool) -> None:
        callback = self._music_activity_callback
        if callback is None:
            return
        try:
            callback(active)
        except Exception:
            _LOGGER.exception("Error in music activity callback")

    def set_reachy_mini(self, reachy_mini) -> None:
        self.reachy_mini = reachy_mini

    def set_http_host_override(self, host: str | None) -> None:
        self._http_host_override = host

    def __del__(self) -> None:
        try:
            self._remove_sendspin_listeners()
            self._clear_sendspin_queue()
            self._stop_sendspin_worker()
            self._sendspin_client = None
        except Exception:
            pass
