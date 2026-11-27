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
    """Stop SDK audio playback without interrupting microphone capture.

    The SDK runs mic capture and push-based playback (TTS, Sendspin) in ONE
    GStreamer pipeline, and ``media.stop_playing()`` sets that whole pipeline
    to NULL. Restarting capture afterwards works, but leaves a mic gap every
    time playback stops - including right when the wake chime starts, which
    clips the start of whatever the user says after the wake word.

    Instead flush without stopping the pipeline (the SDK's barge-in path, as
    the upstream conversation app does, see ha-china 4a5499c):

    - ``audio.clear_player()`` drops queued push-path audio;
    - ``play_sound()`` files (wake chime, timer) run in a separate playbin the
      SDK frees on replacement but exposes no public stop for, so stop it via
      ``audio._sound`` when present; that never touches the mic pipeline.

    Older SDKs without ``clear_player`` fall back to stop + capture restart.
    Every mid-session playback stop MUST go through this helper; only
    shutdown/suspend paths may call ``stop_playing`` directly.
    """
    media = reachy_mini.media
    audio = getattr(media, "audio", None)
    clear_player = getattr(audio, "clear_player", None)
    if not callable(clear_player):
        media.stop_playing()
        try:
            media.start_recording()
        except Exception:
            _LOGGER.warning("Failed to re-arm mic capture after stop_playing", exc_info=True)
        return

    try:
        clear_player()
    except Exception:
        _LOGGER.debug("clear_player failed", exc_info=True)
    sound = getattr(audio, "_sound", None)
    if sound is not None:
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
