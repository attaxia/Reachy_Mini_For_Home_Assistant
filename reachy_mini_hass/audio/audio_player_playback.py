from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import requests

from .audio_player_local import AudioPlayerLocalMixin
from .audio_player_shared import (
    STREAM_FETCH_CHUNK_SIZE,
    _LOGGER,
    rewrite_local_service_url,
    sniff_audio_content_type,
    stop_playback_keep_mic,
)
from .audio_player_stream_decoded import AudioPlayerStreamDecodedMixin
from .audio_player_stream_pcm import AudioPlayerStreamPCMMixin

if TYPE_CHECKING:
    from collections.abc import Callable


# Content types for bundled sound files played through the push path
_LOCAL_CONTENT_TYPES = {
    ".flac": "audio/flac",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
}


class AudioPlayerPlaybackMixin(
    AudioPlayerLocalMixin,
    AudioPlayerStreamDecodedMixin,
    AudioPlayerStreamPCMMixin,
):
    def play(
        self, url: str | list[str], done_callback: Callable[[], None] | None = None, stop_first: bool = True
    ) -> None:
        if stop_first:
            self.stop()
        self._playlist = [url] if isinstance(url, str) else list(url)
        self._done_callback = done_callback
        self._stop_flag.clear()
        if self._playback_thread and self._playback_thread.is_alive():
            _LOGGER.warning("Previous playback still active, stopping it")
            self.stop()
        self._play_next()

    def _play_next(self) -> None:
        if not self._playlist or self._stop_flag.is_set():
            self._on_playback_finished()
            return
        next_url = self._playlist.pop(0)
        _LOGGER.debug("Playing %s", next_url)
        self.is_playing = True
        self._playback_activity_changed()
        self._playback_thread = threading.Thread(target=self._play_file, args=(next_url,), daemon=True)
        self._playback_thread.start()

    def _play_file(self, file_path: str) -> None:
        try:
            if file_path.startswith(("http://", "https://")):
                source_url = rewrite_local_service_url(file_path, getattr(self, "_http_host_override", None))
                streamed = False
                cached_audio = bytearray()
                content_type = ""
                try:
                    request_kwargs = {"stream": True, "timeout": (5.0, 30.0)}
                    try:
                        response_ctx = requests.get(source_url, **request_kwargs)
                    except requests.exceptions.SSLError:
                        request_kwargs["verify"] = False
                        response_ctx = requests.get(source_url, **request_kwargs)

                    with response_ctx as response:
                        response.raise_for_status()
                        content_type = (response.headers.get("Content-Type") or "").lower()
                        stream_iter = response.iter_content(chunk_size=STREAM_FETCH_CHUNK_SIZE)

                        first_chunk = b""
                        for chunk in stream_iter:
                            if chunk:
                                first_chunk = chunk
                                cached_audio.extend(chunk)
                                break

                        if (not content_type) or (content_type == "application/octet-stream"):
                            sniffed = sniff_audio_content_type(first_chunk)
                            if sniffed:
                                content_type = sniffed

                        def caching_iter_content(chunk_size: int = STREAM_FETCH_CHUNK_SIZE):
                            del chunk_size
                            if first_chunk:
                                yield first_chunk
                            for chunk in stream_iter:
                                if chunk:
                                    if chunk is not first_chunk:
                                        cached_audio.extend(chunk)
                                    yield chunk

                        adapted_response = self._iterator_response_adapter(caching_iter_content())
                        if self._is_pcm_content_type(content_type):
                            _LOGGER.info("TTS playback mode: streaming_pcm")
                            streamed = self._stream_pcm_response(adapted_response, content_type)
                        else:
                            _LOGGER.info("TTS playback mode: streaming_decoded")
                            streamed = self._stream_decoded_response(adapted_response, source_url, content_type)
                        if not streamed:
                            for chunk in stream_iter:
                                if chunk:
                                    cached_audio.extend(chunk)
                except Exception as e:
                    _LOGGER.debug("Streaming TTS failed, fallback to memory playback: %s", e)
                if streamed:
                    return
                _LOGGER.info("TTS playback mode: fallback_memory")
                played = self._play_cached_audio(cached_audio, content_type, source_url=source_url)
                if played:
                    return
                _LOGGER.error("Failed to play cached TTS audio from memory")
                return
            if self._stop_flag.is_set():
                return
            if self._play_local_file_pushed(file_path):
                return
            self._play_local_file(file_path)  # fallback: SDK play_sound (ignores our volume)
        except Exception as e:
            _LOGGER.error("Error playing audio: %s", e)
        finally:
            self.is_playing = False
            self._end_voice_mix()
            if self._playlist and not self._stop_flag.is_set():
                self._play_next()
            else:
                self._on_playback_finished()

    def _play_local_file_pushed(self, file_path: str) -> bool:
        """Play a bundled sound (wake chime, timer, thinking) through the push path.

        SDK play_sound() uses its own playbin, which our software volume (the
        HA media player volume, applied as a gain on pushed audio) never
        touches: with the media volume at 30% the voice was ~10 dB quieter
        than the notification sounds. Pushing decoded samples like TTS gives
        both the same volume (and lets the mix bus layer them over music).
        """
        from pathlib import Path

        path = Path(file_path)
        content_type = _LOCAL_CONTENT_TYPES.get(path.suffix.lower(), "")
        try:
            audio_bytes = path.read_bytes()
        except OSError as e:
            _LOGGER.warning("Cannot read sound file %s: %s", file_path, e)
            return False
        return self._play_cached_audio(audio_bytes, content_type, source_url=str(path))

    @staticmethod
    def _iterator_response_adapter(iterator):
        class _ResponseAdapter:
            def __init__(self, iter_obj) -> None:
                self._iter_obj = iter_obj

            def iter_content(self, chunk_size: int = 8192):
                del chunk_size
                return self._iter_obj

        return _ResponseAdapter(iterator)

    def set_mix_bus(self, bus, role: str) -> None:
        """Share a PlaybackMixBus with the other player; role is "music" or "voice"."""
        self._mix_bus = bus
        self._mix_role = role

    def _end_voice_mix(self) -> None:
        bus = getattr(self, "_mix_bus", None)
        if bus is not None and self._mix_role == "voice":
            bus.end_voice()

    def _playback_activity_changed(self) -> None:
        """Hook: is_playing changed (start/finish/pause/stop). AudioPlayer reports music."""

    def _audio_pushed(self, audio_float) -> None:
        """Hook: a chunk was pushed to the speaker. AudioPlayer reports its loudness."""

    def _on_playback_finished(self) -> None:
        self.is_playing = False
        self._playback_activity_changed()
        todo_callback: Callable[[], None] | None = None
        with self._done_callback_lock:
            if self._done_callback:
                todo_callback = self._done_callback
                self._done_callback = None
        if todo_callback:
            try:
                todo_callback()
            except Exception:
                _LOGGER.exception("Unexpected error running done callback")

    def _has_active_playback(self) -> bool:
        """Whether this player has audio in flight that a stop must flush."""
        thread = self._playback_thread
        return bool(self.is_playing or (thread is not None and thread.is_alive()))

    def _flush_if_playing(self) -> None:
        # Every play() calls stop() first (each wake chime, each TTS start);
        # an idle player has nothing to stop, so skip the SDK call entirely.
        if not self._has_active_playback():
            return
        try:
            stop_playback_keep_mic(self.reachy_mini)
        except Exception:
            pass

    def pause(self) -> None:
        self._stop_flag.set()
        self._flush_if_playing()
        self.is_playing = False
        self._playback_activity_changed()

    def resume_playback(self) -> None:
        self._stop_flag.clear()
        if self._playlist:
            self._play_next()

    def stop(self) -> None:
        self._stop_flag.set()
        self._flush_if_playing()
        self._end_voice_mix()
        if self._playback_thread and self._playback_thread.is_alive():
            try:
                self._playback_thread.join(timeout=2.0)
                if self._playback_thread.is_alive():
                    _LOGGER.warning("Playback thread did not stop in time")
            except Exception:
                pass
            self._playback_thread = None
        self._playlist.clear()
        self.is_playing = False
        self._playback_activity_changed()

    def duck(self) -> None:
        self._current_volume = self._duck_volume

    def unduck(self) -> None:
        self._current_volume = self._unduck_volume

    def set_volume(self, volume: int) -> None:
        volume = max(0, min(100, volume))
        self._unduck_volume = volume / 100.0
        self._duck_volume = self._unduck_volume / 2
        self._current_volume = self._unduck_volume

    def suspend(self) -> None:
        _LOGGER.info("Suspending AudioPlayer resources...")
        self.stop()
        _LOGGER.info("AudioPlayer resources suspended")

    def resume(self) -> None:
        _LOGGER.info("Resuming AudioPlayer resources...")
        self._stop_flag.clear()
        _LOGGER.info("AudioPlayer resources resumed")
