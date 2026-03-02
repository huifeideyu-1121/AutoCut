"""
音频加载与元信息：时长、采样率等。
"""
from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass


@dataclass
class AudioMeta:
    path: str
    duration_seconds: float
    sample_rate: int
    channels: int


def load_audio_meta(path: str | Path) -> AudioMeta:
    """读取音频文件元信息（时长、采样率、声道数）。"""
    try:
        from pydub import AudioSegment
    except ImportError:
        raise RuntimeError("pydub required. Install: pip install pydub (and ffmpeg)")

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio not found: {p}")

    suffix = p.suffix.lower()
    if suffix == ".mp3":
        seg = AudioSegment.from_mp3(str(p))
    elif suffix in (".wav", ".wave"):
        seg = AudioSegment.from_wav(str(p))
    elif suffix == ".m4a":
        seg = AudioSegment.from_file(str(p), "m4a")
    else:
        seg = AudioSegment.from_file(str(p))

    return AudioMeta(
        path=str(p.resolve()),
        duration_seconds=len(seg) / 1000.0,
        sample_rate=seg.frame_rate,
        channels=seg.channels,
    )
