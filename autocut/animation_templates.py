"""
动效模板库与溢出处理（区域遮罩渐显版）。
按 image_type 自动分配模板；效果统一为 reveal_fade（区域 alpha 渐显）。
溢出时等比压缩 → 削减层级 → 整图淡入；静态保底 0.3s。
"""
from __future__ import annotations

from typing import Any

LAYER_PRIORITY_ORDER = ("background", "character", "bubble", "text_block", "icon")

STATIC_HOLD_MIN = 0.3
ANIMATION_WINDOW_RATIO = 0.6
COMPRESSION_RATIO_MIN = 0.5
FADE_ONLY_SEGMENT_MAX = 1.0
STAGGER_MIN = 0.15
STAGGER_MAX = 0.45
FADE_DUR_MIN = 0.35
FADE_DUR_MAX = 0.7


def _single_layer_sequence(image_type: str) -> list[dict]:
    """单图层退化：整图 reveal_fade。"""
    return [{"layer": "full", "effect": "reveal_fade", "start": 0.0, "duration": 0.6, "easing": "ease_out"}]


def get_template_for_image_type(image_type: str, template_override: str | None = None) -> str:
    return "spatial_reveal"


def _build_sequence_from_template(
    template: str,
    layers: list[dict],
    segment_duration: float = 3.0,
) -> list[dict]:
    """
    按空间排序生成 sequence（区域已在 layers.py 中排好序）。
    间隔自适应：animation_window / 区域数，限制在 STAGGER_MIN ~ STAGGER_MAX。
    渐显时长：区域少时从容（长 fade），区域多时紧凑（短 fade）。
    """
    fg_layers = [lay for lay in layers
                 if (lay.get("type") or "background").lower() != "background"]
    if not fg_layers:
        return []

    n = len(fg_layers)
    anim_window = max(0.5, segment_duration * ANIMATION_WINDOW_RATIO)

    if n == 1:
        fade_dur = round(min(FADE_DUR_MAX, anim_window), 3)
        return [{
            "layer": fg_layers[0].get("id") or "layer",
            "effect": "reveal_fade",
            "start": 0.0,
            "duration": fade_dur,
            "easing": "ease_out",
        }]

    stagger = anim_window / n
    stagger = max(STAGGER_MIN, min(STAGGER_MAX, stagger))
    fade_dur = round(max(FADE_DUR_MIN, min(FADE_DUR_MAX, stagger * 1.6)), 3)

    sequence: list[dict] = []
    for i, lay in enumerate(fg_layers):
        lid = lay.get("id") or lay.get("type") or "layer"
        sequence.append({
            "layer": lid,
            "effect": "reveal_fade",
            "start": round(i * stagger, 3),
            "duration": fade_dur,
            "easing": "ease_out",
        })
    return sequence


def _total_animation_time(sequence: list[dict]) -> float:
    if not sequence:
        return 0.0
    return max(s["start"] + s["duration"] for s in sequence)


def _apply_compression(sequence: list[dict], ratio: float) -> list[dict]:
    return [
        {
            **s,
            "start": round(s["start"] * ratio, 3),
            "duration": round(s["duration"] * ratio, 3),
        }
        for s in sequence
    ]


def _reduce_layers(sequence: list[dict], layers: list[dict], target_time: float) -> list[dict]:
    """
    削减层级：保留高优先级层级的独立入场，低优先级改为与前一关键层同时出现（start 对齐，短 duration）。
    """
    if not sequence or target_time <= 0:
        return sequence
    order_rank = {t: i for i, t in enumerate(LAYER_PRIORITY_ORDER)}
    layers_by_id = {lay.get("id", lay.get("type", "")): lay for lay in layers}
    # 按优先级排序 sequence（character 优先，然后 bubble/text_block，最后 icon）
    with_rank = [(order_rank.get((layers_by_id.get(s["layer"]) or {}).get("type", ""), 99), s) for s in sequence]
    with_rank.sort(key=lambda x: x[0])
    sorted_seq = [s for _, s in with_rank]
    out: list[dict] = []
    cur_time = 0.0
    for s in sorted_seq:
        start = s["start"]
        duration = s["duration"]
        if cur_time + duration > target_time:
            # 让该层与当前结束时间对齐，缩短 duration
            start = cur_time
            duration = min(duration, max(0.15, target_time - cur_time))
        out.append({**s, "start": round(start, 3), "duration": round(duration, 3)})
        cur_time = max(cur_time, start + duration)
        if cur_time >= target_time:
            break
    return out


def compute_animation_plan(
    layers: list[dict],
    image_type: str,
    segment_duration: float,
    template_override: str | None = None,
) -> dict[str, Any]:
    """
    计算单片段动效编排与溢出处理。
    返回：template, overflow_action, compression_ratio?, sequence, total_animation_time, static_hold_time, overflow_message。
    """
    template = get_template_for_image_type(image_type, template_override)
    # 单图层或 fade_only：整图淡入 0.3s
    n_foreground = sum(1 for lay in layers if (lay.get("type") or "").lower() != "background")
    if segment_duration < STATIC_HOLD_MIN:
        return {
            "template": "fade_only",
            "overflow_action": "fade_only",
            "sequence": [],
            "total_animation_time": 0.0,
            "static_hold_time": segment_duration,
            "overflow_message": "片段过短，无动效",
        }
    if segment_duration < FADE_ONLY_SEGMENT_MAX or n_foreground <= 0 or template == "fade_only":
        seq = _single_layer_sequence(image_type or "unknown")
        total_s = max(s["start"] + s["duration"] for s in seq)
        return {
            "template": "fade_only",
            "overflow_action": "fade_only",
            "sequence": seq,
            "total_animation_time": round(total_s, 2),
            "static_hold_time": round(max(STATIC_HOLD_MIN, segment_duration - total_s), 2),
            "overflow_message": "整图入场动效",
        }

    sequence = _build_sequence_from_template(template, layers, segment_duration)
    if not sequence:
        seq = _single_layer_sequence(image_type or "unknown")
        total_s = max(s["start"] + s["duration"] for s in seq)
        return {
            "template": "fade_only",
            "overflow_action": "fade_only",
            "sequence": seq,
            "total_animation_time": round(total_s, 2),
            "static_hold_time": round(max(STATIC_HOLD_MIN, segment_duration - total_s), 2),
            "overflow_message": "整图入场动效",
        }

    total_raw = _total_animation_time(sequence)
    animation_window = min(segment_duration * ANIMATION_WINDOW_RATIO, segment_duration - STATIC_HOLD_MIN)
    static_hold = segment_duration - animation_window
    if static_hold < STATIC_HOLD_MIN:
        animation_window = segment_duration - STATIC_HOLD_MIN
        static_hold = STATIC_HOLD_MIN

    if total_raw <= 0:
        return {
            "template": template,
            "overflow_action": "none",
            "sequence": sequence,
            "total_animation_time": 0.0,
            "static_hold_time": segment_duration,
            "overflow_message": "无",
        }

    if total_raw <= animation_window:
        return {
            "template": template,
            "overflow_action": "none",
            "sequence": sequence,
            "total_animation_time": total_raw,
            "static_hold_time": round(segment_duration - total_raw, 2),
            "overflow_message": "无",
        }

    ratio = animation_window / total_raw
    if ratio >= COMPRESSION_RATIO_MIN:
        compressed = _apply_compression(sequence, ratio)
        actual_time = _total_animation_time(compressed)
        return {
            "template": template,
            "overflow_action": "compressed",
            "compression_ratio": round(ratio, 2),
            "sequence": compressed,
            "total_animation_time": round(actual_time, 2),
            "static_hold_time": round(segment_duration - actual_time, 2),
            "overflow_message": "动效已压缩",
        }

    reduced = _reduce_layers(sequence, layers, animation_window)
    reduced_time = _total_animation_time(reduced)
    if reduced_time > animation_window:
        r2 = animation_window / reduced_time
        reduced = _apply_compression(reduced, r2)
        reduced_time = _total_animation_time(reduced)
    return {
        "template": template,
        "overflow_action": "reduced",
        "sequence": reduced,
        "total_animation_time": round(reduced_time, 2),
        "static_hold_time": round(segment_duration - reduced_time, 2),
        "overflow_message": "动效已简化",
    }
