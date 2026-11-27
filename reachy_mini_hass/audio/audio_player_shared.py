from __future__ import annotations

import hashlib
import logging
import socket
from urllib.parse import urlparse, urlunparse

_LOGGER = logging.getLogger(__name__)

STREAM_FETCH_CHUNK_SIZE = 2048
UNTHROTTLED_PREROLL_S = 0.35
SENDSPIN_LOCAL_BUFFER_CAPACITY_BYTES = 32_000_000
SENDSPIN_HIGH_WATERMARK_BYTES = 24_000_000
SENDSPIN_LATE_DROP_GRACE_US = 150_000
SENDSPIN_SCHEDULE_AHEAD_LIMIT_US = 2_000_000


def stop_playback_keep_mic(reachy_mini) -> None:
    """Stop SDK audio playback without touching the shared mic pipeline.

    The SDK runs mic capture and push-based playback (TTS, Sendspin) in ONE
    GStreamer pipeline, so neither of its stop paths is usable mid-session:

    - ``media.stop_playing()`` sets the whole pipeline to NULL; restarting
      capture afterwards leaves a mic gap that clips speech right after the
      wake word (the chime starts with a stop).
    - ``audio.clear_player()`` flushes and re-pushes the mixer segment; on the
      robot's GStreamer that leaves the pipeline logging
      ``gst_segment_to_stream_time`` CRITICALs for every buffer (~200/s, even
      when idle) until it is restarted.

    So only stop what is actually producing sound outside the pipeline: the
    separate ``play_sound`` playbin (wake chime, timer), which the SDK exposes
    no public stop for. Push-based players stop by no longer pushing (their
    stop flag / cleared queue); the <= ~0.5 s already queued (real-time push
    preroll + sink latency) plays out. Backends without that playbin fall back
    to stop + capture restart. Only shutdown/suspend paths may call
    ``stop_playing`` directly.
    """
    media = reachy_mini.media
    sound = getattr(getattr(media, "audio", None), "_sound", None)
    if sound is None:
        media.stop_playing()
        try:
            media.start_recording()
        except Exception:
            _LOGGER.warning("Failed to re-arm mic capture after stop_playing", exc_info=True)
        return
    try:
        sound.stop()
    except Exception:
        _LOGGER.debug("Failed to stop play_sound playbin", exc_info=True)


def sniff_audio_content_type(audio_bytes: bytes) -> str:
    if len(audio_bytes) >= 12:
        if audio_bytes.startswith(b"RIFF") and audio_bytes[8:12] == b"WAVE":
            return "audio/wav"
        if audio_bytes.startswith(b"fLaC"):
            return "audio/flac"
        if audio_bytes.startswith(b"OggS"):
            return "audio/ogg"
        if audio_bytes[:4] == b"ID3":
            return "audio/mpeg"
        if audio_bytes[:2] == b"\xff\xfb" or audio_bytes[:2] == b"\xff\xf3" or audio_bytes[:2] == b"\xff\xf2":
            return "audio/mpeg"
        if audio_bytes[:4] == b"ADIF" or (audio_bytes[0] == 0xFF and (audio_bytes[1] & 0xF0) == 0xF0):
            return "audio/aac"
        if audio_bytes[4:8] == b"ftyp":
            return "audio/mp4"
        if audio_bytes.startswith(b"\x1aE\xdf\xa3"):
            return "audio/webm"
    return ""


def rewrite_local_service_url(url: str, host_override: str | None) -> str:
    if not host_override:
        return url
    try:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return url
        hostname = (parsed.hostname or "").lower()
        if hostname not in {"localhost", "127.0.0.1", "::1", "homeassistant.local", "homeassistant"}:
            return url
        netloc = host_override
        if parsed.port is not None:
            netloc = f"{host_override}:{parsed.port}"
        return urlunparse(parsed._replace(netloc=netloc))
    except Exception:
        return url


def get_stable_client_id() -> str:
    try:
        hostname = socket.gethostname()
        hash_input = f"reachy-mini-{hostname}"
        return hashlib.sha256(hash_input.encode()).hexdigest()[:16]
    except Exception:
        return "reachy-mini-default"
