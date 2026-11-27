"""Mix music under a spoken response before it reaches the SDK.

The SDK has a single push input (one appsrc) and places pushed buffers back to
back; it does not mix. When the music player and the TTS player both push in
real time, their chunks interleave: the response gets chopped up with music
fragments and twice real-time audio piles up in the pipeline.

While a response plays, the music player therefore hands its (already ducked)
chunks to this bus instead of pushing them, and the TTS player adds exactly as
many music frames to each of its own chunks before pushing one mixed stream.
The TTS player is the clock: both producers already pace themselves in real
time, so the buffer stays small. Without a response nothing is buffered or
copied: music chunks pass straight through.
"""

from __future__ import annotations

import threading
from collections import deque

import numpy as np

# Max music held for mixing (frames are dropped oldest-first beyond this):
# a stalled TTS stream must not make the music lag behind indefinitely.
MAX_BUFFERED_S = 1.0


def _as_frames(samples: np.ndarray) -> np.ndarray:
    frames = np.asarray(samples, dtype=np.float32)
    return frames.reshape(-1, 1) if frames.ndim == 1 else frames


def _match_channels(frames: np.ndarray, channels: int) -> np.ndarray:
    if frames.shape[1] == channels:
        return frames
    if frames.shape[1] == 1:
        return np.repeat(frames, channels, axis=1)
    mono = frames.mean(axis=1, keepdims=True)
    return mono if channels == 1 else np.repeat(mono, channels, axis=1)


class PlaybackMixBus:
    """Hands music to the voice player while a response is being pushed."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self._lock = threading.Lock()
        self._voice_active = False
        self._music: deque[np.ndarray] = deque()
        self._music_frames = 0
        self._max_frames = max(1, int(MAX_BUFFERED_S * sample_rate))

    @property
    def voice_active(self) -> bool:
        return self._voice_active

    def music_chunk(self, samples: np.ndarray) -> np.ndarray | None:
        """Route one music chunk.

        Returns ``None`` when the chunk is held for mixing under the voice (the
        caller must not push it), otherwise the frames to push: the chunk,
        preceded by any music left over from a response that just ended.
        """
        frames = _as_frames(samples)
        with self._lock:
            if self._voice_active:
                self._music.append(frames)
                self._music_frames += len(frames)
                while self._music_frames > self._max_frames and self._music:
                    self._music_frames -= len(self._music.popleft())
                return None
            if not self._music:
                return frames
            leftover = [_match_channels(f, frames.shape[1]) for f in self._music]
            self._music.clear()
            self._music_frames = 0
        return np.concatenate([*leftover, frames])

    def voice_chunk(self, samples: np.ndarray) -> np.ndarray:
        """Mark a response as playing and mix any held music into this chunk."""
        frames = _as_frames(samples)
        with self._lock:
            self._voice_active = True
            if not self._music:
                return frames
            needed = len(frames)
            taken: list[np.ndarray] = []
            while needed > 0 and self._music:
                head = self._music[0]
                if len(head) <= needed:
                    taken.append(self._music.popleft())
                    needed -= len(head)
                else:
                    taken.append(head[:needed])
                    self._music[0] = head[needed:]
                    needed = 0
            self._music_frames -= len(frames) - needed
        music = np.concatenate([_match_channels(f, frames.shape[1]) for f in taken])
        mixed = frames.copy()
        mixed[: len(music)] += music
        return np.clip(mixed, -1.0, 1.0)

    def end_voice(self) -> None:
        """The response finished or was stopped: music goes straight out again."""
        with self._lock:
            self._voice_active = False
