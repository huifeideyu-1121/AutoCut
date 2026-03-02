"""
单片段程序化动效渲染：图层 + 模板 → 3~5s 视频。
PRD 2.6.5：铺底 → 逐图层入场（缓动）→ 静态保底 0.3s。附录 B 缓动曲线。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

# 与 render_ken_burns 一致
WIDTH = 1920
HEIGHT = 1080
FPS = 30
STATIC_HOLD_MIN = 0.3


# ---------- 缓动曲线（附录 B：t 归一化 0~1，输出 0~1）----------
def ease_linear(t: float) -> float:
    return max(0.0, min(1.0, t))


def ease_out(t: float) -> float:
    """1 - (1-t)²"""
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 2


def ease_out_back(t: float) -> float:
    """超过终点后回弹"""
    t = max(0.0, min(1.0, t))
    return 1.0 + 2.7 * (t - 1) ** 3 + 1.7 * (t - 1) ** 2


def get_easing(name: str):
    if name == "linear":
        return ease_linear
    if name == "ease_out_back":
        return ease_out_back
    return ease_out


# ---------- 单帧效果：progress 0~1 → scale, dx, dy, alpha ----------
def effect_slide_up(progress: float) -> tuple[float, float, float, float]:
    """从下方滑入：y 从 +1 到 0，alpha 0→1。dx 单位：画布比例。"""
    return 1.0, 0.0, (1.0 - progress) * 1.0, progress


def effect_scale_pop(progress: float) -> tuple[float, float, float, float]:
    """缩放弹出：scale 0.5→1，带一点 overshoot 可交给 ease_out_back。"""
    s = 0.5 + 0.5 * progress
    return s, 0.0, 0.0, progress


def effect_fade(progress: float) -> tuple[float, float, float, float]:
    return 1.0, 0.0, 0.0, progress


def get_effect(name: str):
    if name in ("slide_up", "word_drop_in"):
        return effect_slide_up
    if name in ("scale_pop", "bounce_in", "scale_in"):
        return effect_scale_pop
    if name in ("fade", "typewriter"):
        return effect_fade
    return effect_fade


# ---------- 图层加载：crop-to-fill 到 width x height，RGBA ----------
def _load_layer_rgba(path: str | Path, width: int, height: int) -> np.ndarray:
    from PIL import Image
    path = Path(path)
    img = Image.open(path).convert("RGBA")
    arr = np.array(img)
    h, w = arr.shape[:2]
    target_r = width / height
    r = w / h
    if r > target_r:
        new_w = int(h * target_r)
        x0 = (w - new_w) // 2
        arr = arr[:, x0 : x0 + new_w]
    else:
        new_h = int(w / target_r)
        y0 = (h - new_h) // 2
        arr = arr[y0 : y0 + new_h]
    from PIL import Image as PILImage
    pil = PILImage.fromarray(arr)
    pil = pil.resize((width, height), PILImage.Resampling.LANCZOS)
    return np.array(pil)


def _place_layer_on_canvas(
    canvas: np.ndarray,
    layer: np.ndarray,
    dx_ratio: float,
    dy_ratio: float,
    scale: float,
    alpha: float,
    width: int,
    height: int,
) -> None:
    """将 layer（width x height RGBA）按 scale、偏移(dx_ratio*width, dy_ratio*height)、alpha 叠到 canvas 上。"""
    if alpha <= 0:
        return
    from PIL import Image
    from PIL import Image as PILImage
    h, w = layer.shape[:2]
    sw, sh = int(w * scale), int(h * scale)
    if sw <= 0 or sh <= 0:
        return
    pil = PILImage.fromarray(layer)
    pil = pil.resize((sw, sh), PILImage.Resampling.LANCZOS)
    scaled = np.array(pil)
    dx = int(dx_ratio * width)
    dy = int(dy_ratio * height)
    cx, cy = width // 2, height // 2
    x0 = cx - sw // 2 + dx
    y0 = cy - sh // 2 + dy
    for yi in range(sh):
        for xi in range(sw):
            sy, sx = y0 + yi, x0 + xi
            if 0 <= sy < height and 0 <= sx < width:
                a = (scaled[yi, xi, 3] / 255.0) * alpha
                if a <= 0:
                    continue
                for c in range(3):
                    canvas[sy, sx, c] = canvas[sy, sx, c] * (1 - a) + scaled[yi, xi, c] * a
                canvas[sy, sx, 3] = min(255, canvas[sy, sx, 3] + int(255 * a))


def _place_layer_fast(
    canvas: np.ndarray,
    layer: np.ndarray,
    dx_ratio: float,
    dy_ratio: float,
    scale: float,
    alpha: float,
    width: int,
    height: int,
) -> None:
    """向量化叠层：PIL 缩放 + numpy 切片与广播。"""
    if alpha <= 0:
        return
    from PIL import Image as PILImage
    h, w = layer.shape[:2]
    sw, sh = max(1, int(w * scale)), max(1, int(h * scale))
    pil = PILImage.fromarray(layer).resize((sw, sh), PILImage.Resampling.LANCZOS)
    scaled = np.array(pil)
    cx, cy = width // 2, height // 2
    x0 = cx - sw // 2 + int(dx_ratio * width)
    y0 = cy - sh // 2 + int(dy_ratio * height)
    x1 = min(width, x0 + sw)
    y1 = min(height, y0 + sh)
    sx0 = max(0, -x0)
    sy0 = max(0, -y0)
    x0 = max(0, x0)
    y0 = max(0, y0)
    ww = x1 - x0
    hh = y1 - y0
    if ww <= 0 or hh <= 0:
        return
    patch = scaled[sy0 : sy0 + hh, sx0 : sx0 + ww]
    if patch.shape[2] == 3:
        a = np.full((hh, ww, 1), alpha, dtype=np.float32)
    else:
        a = (patch[:, :, 3].astype(np.float32) / 255.0) * alpha
    a = a[:, :, np.newaxis]
    rgb = patch[:, :, :3] if patch.shape[2] >= 3 else patch
    canvas[y0:y0+hh, x0:x0+ww, :3] = (
        canvas[y0:y0+hh, x0:x0+ww, :3].astype(np.float32) * (1 - a)
        + rgb.astype(np.float32) * a
    ).astype(np.uint8)


def _build_sequence_single_layer() -> list[dict]:
    """单图层（整图）：0.3s 淡入。"""
    return [
        {"layer_index": 0, "effect": "fade", "start": 0.0, "duration": 0.3, "easing": "linear"},
    ]


def _build_sequence_character_slide_in(num_foreground: int) -> list[dict]:
    """角色类：背景 0；第一个前景 slide_up 0~0.5s；其余依次 scale_pop 或 fade。"""
    seq = []
    for i in range(num_foreground):
        if i == 0:
            seq.append({"layer_index": 1 + i, "effect": "slide_up", "start": 0.0, "duration": 0.5, "easing": "ease_out"})
        else:
            seq.append({
                "layer_index": 1 + i,
                "effect": "scale_pop",
                "start": 0.3 + i * 0.2,
                "duration": 0.4,
                "easing": "ease_out_back",
            })
    return seq


def _layer_state_at_t(seq_item: dict, t: float, width: int, height: int) -> tuple[float, float, float, float]:
    """返回 (scale, dx_ratio, dy_ratio, alpha)。seq_item 含 start, duration, effect, easing。"""
    start = float(seq_item.get("start", 0))
    duration = float(seq_item.get("duration", 0.3))
    effect_fn = get_effect(seq_item.get("effect", "fade"))
    easing_fn = get_easing(seq_item.get("easing", "ease_out"))
    if t < start:
        return 1.0, 0.0, 0.0, 0.0
    if t >= start + duration:
        return 1.0, 0.0, 0.0, 1.0
    progress = easing_fn((t - start) / duration)
    scale, dx, dy, alpha = effect_fn(progress)
    return scale, dx, dy, alpha


def _sequence_by_layer_index(
    layers: list[dict],
    sequence: list[dict],
) -> list[dict]:
    """将 EDL sequence（layer=id）转为按 layer_index 的列表，便于按索引取图。"""
    id_to_idx: dict[str, int] = {}
    for i, lay in enumerate(layers):
        lid = lay.get("id") or lay.get("type") or str(i)
        id_to_idx[lid] = i
    out = []
    for s in sequence:
        lid = s.get("layer")
        if lid is None:
            continue
        idx = id_to_idx.get(lid)
        if idx is None:
            continue
        out.append({**s, "layer_index": idx})
    return out


def _build_layer_imgs_and_sequence(
    layers: list[dict],
    template: str | None,
    animation: dict | None,
    width: int,
    height: int,
) -> tuple[list[np.ndarray], list[dict], bool]:
    """
    加载图层并解析 sequence。animation 若存在则含 sequence（layer=id）；否则用 template 生成 sequence。
    返回 (layer_imgs, sequence 含 layer_index, single_layer_fade)。
    """
    layers = layers or [{"id": "full", "type": "background", "file": ""}]
    layer_imgs: list[np.ndarray] = []
    for lay in layers:
        path = lay.get("file")
        if not path or not Path(path).exists():
            path = layers[0].get("file")
        layer_imgs.append(_load_layer_rgba(path, width, height))

    n_fg = len(layer_imgs) - 1
    if animation and animation.get("sequence"):
        sequence = _sequence_by_layer_index(layers, animation["sequence"])
    elif n_fg <= 0 or template in ("fade_only", "unknown", ""):
        sequence = _build_sequence_single_layer()
    else:
        sequence = _build_sequence_character_slide_in(n_fg)

    single_layer_fade = (
        len(layer_imgs) == 1 and len(sequence) == 1 and sequence[0].get("layer_index") == 0
    )
    return layer_imgs, sequence, single_layer_fade


def make_animation_clip(
    layers: list[dict],
    duration_seconds: float,
    template: str = "fade_only",
    animation: dict | None = None,
    fps: int = FPS,
    width: int = WIDTH,
    height: int = HEIGHT,
):
    """
    返回单片段动效的 MoviePy VideoClip（无音频），供 CompositeVideoClip 拼接。
    animation 为 compute_animation_plan 的返回（含 sequence 等）；若提供则优先于 template。
    """
    from moviepy import VideoClip

    duration = max(STATIC_HOLD_MIN, duration_seconds)
    layer_imgs, sequence, single_layer_fade = _build_layer_imgs_and_sequence(
        layers, template, animation, width, height
    )

    def get_frame(t: float) -> np.ndarray:
        if single_layer_fade:
            out = np.ones((height, width, 4), dtype=np.uint8) * 255
        else:
            out = layer_imgs[0].copy()
            if out.shape[2] == 3:
                out = np.concatenate([out, np.full((*out.shape[:2], 1), 255, dtype=np.uint8)], axis=2)
        for seq_item in sequence:
            idx = seq_item.get("layer_index", seq_item.get("layer", 0))
            if isinstance(idx, str):
                continue
            if idx >= len(layer_imgs):
                continue
            scale, dx, dy, alpha = _layer_state_at_t(seq_item, t, width, height)
            _place_layer_fast(out, layer_imgs[idx], dx, dy, scale, alpha, width, height)
        return out[:, :, :3]

    clip = VideoClip(get_frame, duration=duration)
    clip.fps = fps
    return clip


def render_segment_animation(
    layers: list[dict],
    template: str,
    duration_seconds: float,
    output_path: str | Path,
    animation: dict | None = None,
    fps: int = FPS,
    width: int = WIDTH,
    height: int = HEIGHT,
) -> Path:
    """
    将单片段渲染为带动效的短视频。
    layers: [{"id", "type", "file"}, ...]，至少一项（background 或 full）。
    template: 如 "character_slide_in" / "fade_only"。
    animation: 可选，compute_animation_plan 的返回，含 sequence 时优先使用。
    duration_seconds: 总时长（含至少 0.3s 静态）。
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(STATIC_HOLD_MIN + 0.5, duration_seconds)
    if not layers or not layers[0].get("file"):
        raise ValueError("layers[0].file is required")

    clip = make_animation_clip(
        layers, duration, template=template, animation=animation,
        fps=fps, width=width, height=height,
    )
    clip.write_videofile(
        str(output_path),
        fps=fps,
        codec="libx264",
        audio=False,
        logger=None,
        ffmpeg_params=["-pix_fmt", "yuv420p"],
    )
    clip.close()
    return output_path
