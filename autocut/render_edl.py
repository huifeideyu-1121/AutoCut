"""
从 EDL 渲染完整 MP4：多 clip 拼接、转场重叠、叠加音频。
支持分辨率预设、帧率、输出格式（MP4/MOV/WebM）、音频编码（AAC/MP3）。
先写入临时文件，成功后再替换目标文件，避免超时/中断导致生成不完整 MP4（moov atom 缺失）。
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable


def _stage_log(msg: str) -> None:
    """写入 stderr 与进度文件，便于用户用 tail -f 看进度。"""
    try:
        from .progress_log import log_progress
        log_progress(f"[AutoCut] 阶段: {msg}")
    except Exception:
        print(f"[AutoCut] 阶段: {msg}", flush=True)

from .render_ken_burns import make_ken_burns_clip, WIDTH, HEIGHT, FPS

PREVIEW_WIDTH, PREVIEW_HEIGHT = 1280, 720

# 分辨率预设（宽, 高）
RESOLUTION_PRESETS: dict[str, tuple[int, int]] = {
    "720p": (1280, 720),
    "1080p": (1920, 1080),
    "1080x1920": (1080, 1920),
    "2k": (2560, 1440),
    "4k": (3840, 2160),
}
# 帧率可选
FPS_OPTIONS = (24, 30, 60)
# 输出格式 -> (视频 codec, 扩展名)
OUTPUT_FORMATS: dict[str, tuple[str, str]] = {
    "mp4": ("libx264", ".mp4"),
    "mov": ("libx264", ".mov"),
    "webm": ("libvpx-vp9", ".webm"),
}
AUDIO_CODECS = ("aac", "mp3")


def _flatten_edl_clips(edl: dict, image_folder: Path) -> list[dict]:
    """将 EDL 压平为按时间排序的 clip 列表，每项含 start_time, end_time, image_path, ken_burns, transition_*；若已扩展则含 layers, animation。"""
    clips = []
    for seg in edl.get("segments", []):
        for c in seg.get("clips", []):
            raw = c.get("image_path") or c.get("image", "")
            img_path = Path(raw) if raw else (image_folder / c.get("image", ""))
            if not img_path.is_absolute():
                img_path = (image_folder / img_path).resolve()
            flat = {
                "start_time": c["start_time"],
                "end_time": c["end_time"],
                "image_path": img_path,
                "ken_burns": c.get("ken_burns", {"type": "static"}),
                "transition_in": c.get("transition_in", "crossfade"),
                "transition_duration": float(c.get("transition_duration", 0.5)),
            }
            if c.get("layers") is not None:
                flat["layers"] = c["layers"]
            if c.get("animation") is not None:
                flat["animation"] = c["animation"]
            clips.append(flat)
    return sorted(clips, key=lambda x: x["start_time"])


def render_edl_to_mp4(
    edl_path: str | Path,
    audio_path: str | Path,
    output_mp4_path: str | Path,
    image_folder: str | Path | None = None,
    fps: int = FPS,
    width: int = WIDTH,
    height: int = HEIGHT,
    resolution: str | None = None,
    output_format: str = "mp4",
    audio_codec: str = "aac",
    progress_callback: Callable[[int, int], None] | None = None,
) -> Path:
    """
    根据 EDL 和音频渲染视频。
    image_folder: 若 EDL 中 image_path 为相对路径，则基于此目录解析。
    resolution: 可选预设 "720p"|"1080p"|"2k"|"4k"，覆盖 width/height。
    output_format: "mp4"|"mov"|"webm"；若 output_mp4_path 无扩展名则按此补全。
    audio_codec: "aac"|"mp3"。
    progress_callback: 可选，渲染时每完成一个片段调用 progress_callback(当前索引, 总片段数)。
    """
    from moviepy import AudioFileClip, CompositeVideoClip

    edl_path = Path(edl_path)
    audio_path = Path(audio_path)
    out_path = Path(output_mp4_path)
    if resolution and resolution.lower() in RESOLUTION_PRESETS:
        width, height = RESOLUTION_PRESETS[resolution.lower()]
    fps = int(fps) if fps in FPS_OPTIONS else FPS
    fmt = (output_format or "mp4").strip().lower()
    if fmt not in OUTPUT_FORMATS:
        fmt = "mp4"
    codec, ext = OUTPUT_FORMATS[fmt]
    if out_path.suffix.lower() not in {".mp4", ".mov", ".webm"}:
        out_path = out_path.with_suffix(ext)
    acodec = (audio_codec or "aac").strip().lower()
    if acodec not in AUDIO_CODECS:
        acodec = "aac"

    edl = json.loads(edl_path.read_text(encoding="utf-8"))
    base = image_folder or edl_path.parent
    base = Path(base)
    clips_flat = _flatten_edl_clips(edl, base)

    if not clips_flat:
        raise ValueError("EDL has no clips")

    res_label = resolution or f"{width}x{height}"
    _stage_log(f"渲染视频 ({res_label})，共 {len(clips_flat)} 个片段…")

    video_clips = []
    for i, c in enumerate(clips_flat):
        duration = c["end_time"] - c["start_time"]
        if duration <= 0:
            continue
        layers = c.get("layers")
        animation = c.get("animation")
        use_animation = False
        if layers and animation:
            layers_resolved = []
            for lay in layers:
                f = lay.get("file")
                if not f:
                    f = str(c["image_path"])
                p = Path(f)
                if not p.is_absolute():
                    p = (base / p).resolve()
                layers_resolved.append({**lay, "file": str(p)})
            first_file = layers_resolved[0].get("file") if layers_resolved else ""
            if first_file and Path(first_file).exists():
                use_animation = True
                from .render_animation import make_animation_clip
                kb_clip = make_animation_clip(
                    layers_resolved,
                    duration,
                    template=animation.get("template", "fade_only"),
                    animation=animation,
                    fps=fps,
                    width=width,
                    height=height,
                )
            else:
                if first_file:
                    _stage_log(f"动效图层文件不存在，回退 Ken Burns: {first_file[:80]}...")
        if not use_animation:
            kb_clip = make_ken_burns_clip(
                c["image_path"],
                duration,
                c["ken_burns"],
                fps=fps,
                width=width,
                height=height,
            )
        kb_clip = kb_clip.with_start(c["start_time"])
        if progress_callback:
            progress_callback(i + 1, len(clips_flat))
        # 每 10 个片段在终端打一条，避免刷屏
        if (i + 1) % 10 == 0 or (i + 1) == len(clips_flat):
            _stage_log(f"渲染片段 {i + 1}/{len(clips_flat)}")
        trans_dur = min(c["transition_duration"], duration * 0.4)
        if i > 0 and trans_dur > 0 and c["transition_in"] != "cut":
            try:
                from moviepy import vfx
                if c["transition_in"] == "crossfade":
                    kb_clip = kb_clip.with_effects([vfx.CrossFadeIn(trans_dur)])
                elif c["transition_in"] == "fade":
                    kb_clip = kb_clip.with_effects([vfx.CrossFadeIn(trans_dur)])
            except Exception:
                pass
        video_clips.append(kb_clip)

    composite = CompositeVideoClip(video_clips, size=(width, height))
    if audio_path.exists():
        audio = AudioFileClip(str(audio_path))
        composite = composite.with_audio(audio)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 先写到临时文件，成功后再替换目标，避免中断/超时产生「moov atom not found」的残损 MP4
    temp_path = out_path.parent / (out_path.stem + "_rendering" + out_path.suffix)
    _stage_log("编码输出文件（最后一步，可能较久）…")
    ffmpeg_extra = []
    if fmt != "webm":
        ffmpeg_extra = ["-pix_fmt", "yuv420p", "-profile:v", "main", "-level", "4.0"]
        if fmt == "mp4":
            ffmpeg_extra.extend(["-movflags", "+faststart"])
    try:
        composite.write_videofile(
            str(temp_path),
            fps=fps,
            codec=codec,
            audio_codec=acodec,
            logger=None,
            ffmpeg_params=ffmpeg_extra,
        )
        shutil.move(str(temp_path), str(out_path))
        _stage_log(f"渲染完成: {out_path}")
    except Exception:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass
        raise
    finally:
        for c in video_clips:
            try:
                c.close()
            except Exception:
                pass
        try:
            composite.close()
        except Exception:
            pass
    return out_path
