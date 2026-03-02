"""
单图 Ken Burns 运镜渲染。
V1：1080p 30fps，图片裁切填满画幅，支持 zoom_in / zoom_out / pan_* 。
"""
from __future__ import annotations

import numpy as np
from pathlib import Path
from typing import Any

# V1 固定输出
WIDTH = 1920
HEIGHT = 1080
FPS = 30


def _load_image_crop_fill(path: str | Path, width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    """加载图片并裁切填满 width x height（crop to fill）。"""
    from PIL import Image
    img = Image.open(path).convert("RGB")
    arr = np.array(img)
    h, w = arr.shape[:2]
    target_r = width / height
    r = w / h
    if r > target_r:
        # 图更宽，裁左右
        new_w = int(h * target_r)
        x0 = (w - new_w) // 2
        arr = arr[:, x0 : x0 + new_w]
    else:
        # 图更高，裁上下
        new_h = int(w / target_r)
        y0 = (h - new_h) // 2
        arr = arr[y0 : y0 + new_h]
    from PIL import Image as PILImage
    pil = PILImage.fromarray(arr)
    pil = pil.resize((width, height), PILImage.Resampling.LANCZOS)
    return np.array(pil)


def _zoom_frame(
    frame: np.ndarray, t: float, duration: float, from_scale: float, to_scale: float,
    width: int = WIDTH, height: int = HEIGHT,
) -> np.ndarray:
    """对一帧做缩放，居中裁剪到 width x height。"""
    from PIL import Image
    progress = t / duration if duration > 0 else 1.0
    progress = min(1.0, max(0.0, progress))
    scale = from_scale + (to_scale - from_scale) * progress
    w, h = int(width * scale), int(height * scale)
    pil = Image.fromarray(frame)
    pil = pil.resize((w, h), Image.Resampling.LANCZOS)
    arr = np.array(pil)
    y0 = max(0, (arr.shape[0] - height) // 2)
    x0 = max(0, (arr.shape[1] - width) // 2)
    return arr[y0 : y0 + height, x0 : x0 + width]


def _pan_frame(
    frame: np.ndarray, t: float, duration: float, direction: str,
    distance_pct: float = 0.10, width: int = WIDTH, height: int = HEIGHT,
) -> np.ndarray:
    """平移：在已为 width x height 的图上做平移裁剪。direction: left/right/up/down。"""
    from PIL import Image
    pad_x = int(width * distance_pct)
    pad_y = int(height * distance_pct)
    pil = Image.fromarray(frame)
    # 先放大到 (WIDTH+2*pad_x) x (HEIGHT+2*pad_y)，再根据 t 取不同区域
    big_w, big_h = width + 2 * pad_x, height + 2 * pad_y
    pil = pil.resize((big_w, big_h), Image.Resampling.LANCZOS)
    arr = np.array(pil)
    progress = t / duration if duration > 0 else 1.0
    progress = min(1.0, max(0.0, progress))
    if direction == "left":
        x0 = int(2 * pad_x * (1 - progress))  # 从 2*pad_x 到 0
        y0 = 0
    elif direction == "right":
        x0 = int(2 * pad_x * progress)  # 从 0 到 2*pad_x
        y0 = 0
    elif direction == "up":
        x0 = 0
        y0 = int(2 * pad_y * (1 - progress))
    else:  # down
        x0 = 0
        y0 = int(2 * pad_y * progress)
    x0 = max(0, min(x0, arr.shape[1] - width))
    y0 = max(0, min(y0, arr.shape[0] - height))
    return arr[y0 : y0 + height, x0 : x0 + width]


def make_ken_burns_clip(
    image_path: str | Path,
    duration_seconds: float,
    ken_burns: dict,
    fps: int = FPS,
    width: int = WIDTH,
    height: int = HEIGHT,
):
    """
    生成单图 Ken Burns 效果的 MoviePy 视频 clip（无音频）。
    ken_burns: {"type": "static"|"none"|"zoom_in"|"zoom_out"|"pan_left"|...}; "static"/"none" = 无运镜。
    """
    from moviepy import ImageClip, VideoClip

    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    frame_0 = _load_image_crop_fill(path, width, height)
    kb_type = (ken_burns.get("type") or "zoom_in").lower()
    duration = max(0.1, duration_seconds)

    if kb_type in ("static", "none"):
        def get_frame(t):
            return frame_0
    elif kb_type == "zoom_in":
        from_s = float(ken_burns.get("from_scale", 1.0))
        to_s = float(ken_burns.get("to_scale", 1.15))
        def get_frame(t):
            return _zoom_frame(frame_0, t, duration, from_s, to_s, width, height)
    elif kb_type == "zoom_out":
        from_s = float(ken_burns.get("from_scale", 1.15))
        to_s = float(ken_burns.get("to_scale", 1.0))
        def get_frame(t):
            return _zoom_frame(frame_0, t, duration, from_s, to_s, width, height)
    elif kb_type.startswith("pan_"):
        direction = kb_type.replace("pan_", "")
        dist = float(ken_burns.get("distance_pct", 0.10))
        def get_frame(t):
            return _pan_frame(frame_0, t, duration, direction, dist, width, height)
    else:
        def get_frame(t):
            return _zoom_frame(frame_0, t, duration, 1.0, 1.15, width, height)

    clip = VideoClip(get_frame, duration=duration)
    clip.fps = fps
    return clip


def render_ken_burns_to_file(
    image_path: str | Path,
    duration_seconds: float,
    ken_burns: dict,
    output_path: str | Path,
    fps: int = FPS,
) -> Path:
    """
    渲染单图 Ken Burns 到 MP4 文件（无音频）。
    验收：一张图 + 运镜能输出约 5 秒视频片段。
    """
    clip = make_ken_burns_clip(image_path, duration_seconds, ken_burns, fps=fps)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    clip.write_videofile(str(out), fps=fps, codec="libx264", audio=False, logger=None, ffmpeg_params=["-pix_fmt", "yuv420p"])
    clip.close()
    return out
