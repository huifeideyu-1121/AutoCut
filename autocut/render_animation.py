"""
单片段动效渲染（区域遮罩渐显版 + 旧图层叠加兼容）。
新方案：inpainted 背景 + 原图矩形区域 alpha 渐显，零画质损伤。
旧方案：图层 PNG 叠加（加载旧工程时使用）。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

WIDTH = 1920
HEIGHT = 1080
FPS = 30
STATIC_HOLD_MIN = 0.3
FEATHER_DEFAULT = 12


# ---------------------------------------------------------------------------
# 缓动曲线
# ---------------------------------------------------------------------------

def ease_linear(t: float) -> float:
    return max(0.0, min(1.0, t))


def ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 2


def ease_out_back(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 + 2.7 * (t - 1) ** 3 + 1.7 * (t - 1) ** 2


def get_easing(name: str):
    if name == "linear":
        return ease_linear
    if name == "ease_out_back":
        return ease_out_back
    return ease_out


# ---------------------------------------------------------------------------
# 模式检测
# ---------------------------------------------------------------------------

def _is_region_mode(layers: list[dict]) -> bool:
    """layers 中有 bbox 字段即为区域遮罩渐显模式。"""
    return any(lay.get("bbox") for lay in layers)


# ---------------------------------------------------------------------------
# 区域遮罩渐显渲染（新方案）
# ---------------------------------------------------------------------------

def _load_image_rgb(path: str | Path, width: int, height: int) -> np.ndarray:
    """加载图片并 crop-to-fill 到 width x height，返回 RGB uint8。"""
    from PIL import Image
    img = Image.open(path).convert("RGB")
    arr = np.array(img)
    h, w = arr.shape[:2]
    target_r = width / height
    r = w / h
    if r > target_r:
        new_w = int(h * target_r)
        x0 = (w - new_w) // 2
        arr = arr[:, x0: x0 + new_w]
    else:
        new_h = int(w / target_r)
        y0 = (h - new_h) // 2
        arr = arr[y0: y0 + new_h]
    pil = Image.fromarray(arr).resize((width, height), Image.Resampling.LANCZOS)
    return np.array(pil)


def _create_feathered_rect_mask(h: int, w: int, feather: int = FEATHER_DEFAULT) -> np.ndarray:
    """生成 (h, w) float32 mask，中心 1.0、边缘 feather 像素渐变到 0.0。"""
    mask = np.ones((h, w), dtype=np.float32)
    if feather <= 0:
        return mask
    f = min(feather, h // 2, w // 2)
    if f <= 0:
        return mask
    ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
    for i in range(f):
        mask[i, :] = np.minimum(mask[i, :], ramp[i])
        mask[h - 1 - i, :] = np.minimum(mask[h - 1 - i, :], ramp[i])
        mask[:, i] = np.minimum(mask[:, i], ramp[i])
        mask[:, w - 1 - i] = np.minimum(mask[:, w - 1 - i], ramp[i])
    return mask


def _compute_region_alpha(seq_item: dict, t: float) -> float:
    """计算单个区域在 t 时刻的 alpha（0→1）。"""
    start = float(seq_item.get("start", 0))
    duration = float(seq_item.get("duration", 0.3))
    easing_fn = get_easing(seq_item.get("easing", "ease_out"))
    if t < start:
        return 0.0
    if t >= start + duration:
        return 1.0
    return easing_fn((t - start) / duration)


def _bbox_to_canvas_coords(
    bbox: list[int], orig_w: int, orig_h: int, canvas_w: int, canvas_h: int,
) -> tuple[int, int, int, int]:
    """将原图坐标系的 bbox [x, y, w, h] 映射到 canvas 坐标系（crop-to-fill 后）。"""
    bx, by, bw, bh = bbox
    target_r = canvas_w / canvas_h
    r = orig_w / orig_h
    if r > target_r:
        crop_w = int(orig_h * target_r)
        x_off = (orig_w - crop_w) // 2
        scale = canvas_w / crop_w
        cx = int((bx - x_off) * scale)
        cy = int(by * scale)
    else:
        crop_h = int(orig_w / target_r)
        y_off = (orig_h - crop_h) // 2
        scale = canvas_h / crop_h
        cx = int(bx * scale)
        cy = int((by - y_off) * scale)
    cw = max(1, int(bw * scale))
    ch = max(1, int(bh * scale))
    return cx, cy, cw, ch


def _load_label_map_scaled(
    label_map_file: str, width: int, height: int,
) -> np.ndarray | None:
    """加载区域标签图并缩放到 canvas 尺寸（最近邻插值保持整数标签）。"""
    import cv2
    if not label_map_file or not Path(label_map_file).exists():
        return None
    lm = cv2.imread(label_map_file, cv2.IMREAD_GRAYSCALE)
    if lm is None:
        return None
    from PIL import Image
    h, w = lm.shape[:2]
    target_r = width / height
    r = w / h
    if r > target_r:
        crop_w = int(h * target_r)
        x_off = (w - crop_w) // 2
        lm = lm[:, x_off:x_off + crop_w]
    else:
        crop_h = int(w / target_r)
        y_off = (h - crop_h) // 2
        lm = lm[y_off:y_off + crop_h]
    lm_pil = Image.fromarray(lm).resize((width, height), Image.Resampling.NEAREST)
    return np.array(lm_pil)


def _build_shape_masks(
    label_map: np.ndarray, region_layers: list[dict], blur_radius: int = 9,
) -> dict[str, np.ndarray]:
    """从标签图为每个区域生成形状 mask（膨胀+高斯模糊柔化边缘），全画幅 float32。"""
    import cv2
    masks: dict[str, np.ndarray] = {}
    for ri, lay in enumerate(region_layers):
        rid = lay.get("id", f"region_{ri}")
        region_idx = ri + 1
        binary = (label_map == region_idx).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.dilate(binary, k)
        blurred = cv2.GaussianBlur(binary.astype(np.float32), (blur_radius * 2 + 1, blur_radius * 2 + 1), 0)
        masks[rid] = blurred / 255.0
    return masks


def _make_region_clip(
    layers: list[dict],
    duration_seconds: float,
    animation: dict | None,
    fps: int,
    width: int,
    height: int,
):
    """区域遮罩渐显模式的 VideoClip 生成（形状 mask 或矩形 fallback）。"""
    from moviepy import VideoClip

    bg_layer = layers[0]
    bg_file = bg_layer.get("file", "")
    label_map_file = bg_layer.get("label_map_file", "")
    region_layers = [lay for lay in layers if lay.get("bbox")]
    orig_file = region_layers[0].get("file", bg_file) if region_layers else bg_file

    bg_rgb = _load_image_rgb(bg_file, width, height)
    orig_rgb = _load_image_rgb(orig_file, width, height)

    from PIL import Image
    orig_pil = Image.open(orig_file)
    orig_w, orig_h = orig_pil.size

    label_map = _load_label_map_scaled(label_map_file, width, height)
    use_shape_mask = label_map is not None

    if use_shape_mask:
        shape_masks = _build_shape_masks(label_map, region_layers, blur_radius=11)

    id_to_layer = {lay.get("id"): lay for lay in region_layers}
    id_to_index = {lay.get("id"): i for i, lay in enumerate(region_layers)}
    sequence = (animation or {}).get("sequence", [])
    total_anim_time = float((animation or {}).get("total_animation_time", 0))

    # 片段过短（< 1.5s）时跳过逐区域动画，直接展示原图
    MIN_DURATION_FOR_ANIMATION = 1.5
    skip_animation = duration_seconds < MIN_DURATION_FOR_ANIMATION

    region_seq: list[dict] = []
    if not skip_animation:
        for s in sequence:
            lid = s.get("layer")
            lay = id_to_layer.get(lid)
            if not lay or not lay.get("bbox"):
                continue
            entry = {**s, "region_id": lid}
            if not use_shape_mask:
                cx, cy, cw, ch = _bbox_to_canvas_coords(
                    lay["bbox"], orig_w, orig_h, width, height
                )
                cx = max(0, min(cx, width - 1))
                cy = max(0, min(cy, height - 1))
                cw = min(cw, width - cx)
                ch = min(ch, height - cy)
                if cw <= 0 or ch <= 0:
                    continue
                feather = min(FEATHER_DEFAULT, cw // 4, ch // 4)
                entry.update(cx=cx, cy=cy, cw=cw, ch=ch,
                             mask=_create_feathered_rect_mask(ch, cw, feather))
            region_seq.append(entry)

    duration = max(STATIC_HOLD_MIN, duration_seconds)

    def get_frame(t: float) -> np.ndarray:
        if skip_animation:
            return orig_rgb.copy()
        if t >= total_anim_time and total_anim_time > 0:
            return orig_rgb.copy()

        canvas = bg_rgb.copy()
        for r in region_seq:
            alpha = _compute_region_alpha(r, t)
            if alpha <= 0:
                continue
            if use_shape_mask:
                rid = r["region_id"]
                smask = shape_masks.get(rid)
                if smask is None:
                    continue
                a = (smask * alpha)[:, :, np.newaxis]
                canvas = (
                    orig_rgb.astype(np.float32) * a
                    + canvas.astype(np.float32) * (1.0 - a)
                ).astype(np.uint8)
            else:
                x, y, w, h = r["cx"], r["cy"], r["cw"], r["ch"]
                a = (r["mask"] * alpha)[:, :, np.newaxis]
                canvas[y:y+h, x:x+w] = (
                    orig_rgb[y:y+h, x:x+w].astype(np.float32) * a
                    + canvas[y:y+h, x:x+w].astype(np.float32) * (1.0 - a)
                ).astype(np.uint8)
        return canvas

    clip = VideoClip(get_frame, duration=duration)
    clip.fps = fps
    return clip


# ---------------------------------------------------------------------------
# 旧图层叠加渲染（向后兼容）
# ---------------------------------------------------------------------------

def effect_slide_up(progress: float) -> tuple[float, float, float, float]:
    return 1.0, 0.0, (1.0 - progress) * 1.0, progress


def effect_scale_pop(progress: float) -> tuple[float, float, float, float]:
    s = 0.5 + 0.5 * progress
    return s, 0.0, 0.0, progress


def effect_fade(progress: float) -> tuple[float, float, float, float]:
    return 1.0, 0.0, 0.0, progress


def get_effect(name: str):
    if name in ("slide_up", "word_drop_in"):
        return effect_slide_up
    if name in ("scale_pop", "bounce_in", "scale_in"):
        return effect_scale_pop
    if name in ("fade", "typewriter", "reveal_fade"):
        return effect_fade
    return effect_fade


def _load_layer_rgba(path: str | Path, width: int, height: int) -> np.ndarray:
    from PIL import Image
    img = Image.open(Path(path)).convert("RGBA")
    arr = np.array(img)
    h, w = arr.shape[:2]
    target_r = width / height
    r = w / h
    if r > target_r:
        new_w = int(h * target_r)
        x0 = (w - new_w) // 2
        arr = arr[:, x0: x0 + new_w]
    else:
        new_h = int(w / target_r)
        y0 = (h - new_h) // 2
        arr = arr[y0: y0 + new_h]
    pil = Image.fromarray(arr).resize((width, height), Image.Resampling.LANCZOS)
    return np.array(pil)


def _place_layer_fast(
    canvas: np.ndarray, layer: np.ndarray,
    dx_ratio: float, dy_ratio: float, scale: float, alpha: float,
    width: int, height: int,
) -> None:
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
    x1, y1 = min(width, x0 + sw), min(height, y0 + sh)
    sx0, sy0 = max(0, -x0), max(0, -y0)
    x0, y0 = max(0, x0), max(0, y0)
    ww, hh = x1 - x0, y1 - y0
    if ww <= 0 or hh <= 0:
        return
    patch = scaled[sy0:sy0 + hh, sx0:sx0 + ww]
    if patch.shape[2] == 3:
        a = np.full((hh, ww), alpha, dtype=np.float32)
    else:
        a = (patch[:, :, 3].astype(np.float32) / 255.0) * alpha
    a = a[:, :, np.newaxis]
    rgb = patch[:, :, :3]
    canvas[y0:y0 + hh, x0:x0 + ww, :3] = (
        canvas[y0:y0 + hh, x0:x0 + ww, :3].astype(np.float32) * (1 - a)
        + rgb.astype(np.float32) * a
    ).astype(np.uint8)


def _layer_state_at_t(seq_item: dict, t: float, width: int, height: int) -> tuple[float, float, float, float]:
    start = float(seq_item.get("start", 0))
    duration = float(seq_item.get("duration", 0.3))
    effect_fn = get_effect(seq_item.get("effect", "fade"))
    easing_fn = get_easing(seq_item.get("easing", "ease_out"))
    if t < start:
        return 1.0, 0.0, 0.0, 0.0
    if t >= start + duration:
        return 1.0, 0.0, 0.0, 1.0
    progress = easing_fn((t - start) / duration)
    return effect_fn(progress)


def _sequence_by_layer_index(layers: list[dict], sequence: list[dict]) -> list[dict]:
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


def _make_legacy_clip(
    layers: list[dict],
    duration_seconds: float,
    template: str,
    animation: dict | None,
    fps: int,
    width: int,
    height: int,
):
    """旧图层叠加模式的 VideoClip 生成。"""
    from moviepy import VideoClip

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
        sequence = [{"layer_index": 0, "effect": "fade", "start": 0.0, "duration": 0.3, "easing": "linear"}]
    else:
        seq = []
        for i in range(n_fg):
            seq.append({
                "layer_index": 1 + i,
                "effect": "reveal_fade" if i == 0 else "fade",
                "start": 0.3 * i,
                "duration": 0.4,
                "easing": "ease_out",
            })
        sequence = seq

    single_layer_fade = (
        len(layer_imgs) == 1 and len(sequence) == 1 and sequence[0].get("layer_index") == 0
    )
    duration = max(STATIC_HOLD_MIN, duration_seconds)

    def get_frame(t: float) -> np.ndarray:
        if single_layer_fade:
            out = np.ones((height, width, 4), dtype=np.uint8) * 255
        else:
            out = layer_imgs[0].copy()
            if out.shape[2] == 3:
                out = np.concatenate([out, np.full((*out.shape[:2], 1), 255, dtype=np.uint8)], axis=2)
        for seq_item in sequence:
            idx = seq_item.get("layer_index", 0)
            if isinstance(idx, str) or idx >= len(layer_imgs):
                continue
            scale, dx, dy, alpha = _layer_state_at_t(seq_item, t, width, height)
            _place_layer_fast(out, layer_imgs[idx], dx, dy, scale, alpha, width, height)
        return out[:, :, :3]

    clip = VideoClip(get_frame, duration=duration)
    clip.fps = fps
    return clip


# ---------------------------------------------------------------------------
# 公共入口
# ---------------------------------------------------------------------------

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
    返回单片段动效的 MoviePy VideoClip（无音频）。
    自动检测 layers 是否含 bbox 字段来选择渲染模式：
    - 有 bbox → 区域遮罩渐显（新方案）
    - 无 bbox → 图层叠加（旧方案兼容）
    """
    if _is_region_mode(layers):
        return _make_region_clip(layers, duration_seconds, animation, fps, width, height)
    return _make_legacy_clip(layers, duration_seconds, template, animation, fps, width, height)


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
    """将单片段渲染为带动效的短视频。"""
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
        str(output_path), fps=fps, codec="libx264",
        audio=False, logger=None, ffmpeg_params=["-pix_fmt", "yuv420p"],
    )
    clip.close()
    return output_path
