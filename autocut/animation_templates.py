"""
动效模板库与溢出处理。PRD 2.6.4 / 程序化动效引擎_需求确认.md：
按 image_type 自动分配模板；溢出时等比压缩 → 削减层级 → 整图淡入；静态保底 0.3s。
"""
from __future__ import annotations

from typing import Any

# 按图片类型默认模板（相邻交替暂不做）
DEFAULT_TEMPLATE_BY_IMAGE_TYPE: dict[str, str] = {
    "character": "character_slide_in",
    "character_info": "character_first",
    "title_card": "title_word_by_word",
    "unknown": "fade_only",
}

# 削减层级时的保留顺序（先砍 → 后砍）
LAYER_PRIORITY_ORDER = ("background", "character", "bubble", "text_block", "icon")

# 每个模板：[(layer_type, effect, start, duration, easing), ...]，background 不参与 sequence
def _seq(*steps: tuple[str, str, float, float, str]) -> list[tuple[str, str, float, float, str]]:
    return list(steps)

TEMPLATE_SEQUENCES: dict[str, list[tuple[str, str, float, float, str]]] = {
    # 角色类
    "character_slide_in": _seq(
        ("character", "slide_up", 0.0, 0.5, "ease_out"),
        ("icon", "bounce_in", 0.2, 0.4, "ease_out_back"),
        ("bubble", "scale_pop", 0.3, 0.4, "ease_out_back"),
        ("text_block", "fade", 0.5, 0.3, "linear"),
    ),
    "bubble_pop": _seq(
        ("character", "slide_up", 0.0, 0.4, "ease_out"),
        ("bubble", "scale_pop", 0.25, 0.45, "ease_out_back"),
        ("text_block", "fade", 0.6, 0.35, "linear"),
        ("icon", "bounce_in", 0.2, 0.4, "ease_out_back"),
    ),
    "text_typewriter": _seq(
        ("character", "slide_up", 0.0, 0.5, "ease_out"),
        ("bubble", "scale_pop", 0.3, 0.3, "ease_out_back"),
        ("text_block", "typewriter", 0.6, 1.2, "linear"),
        ("icon", "bounce_in", 0.2, 0.4, "ease_out_back"),
    ),
    "icon_bounce": _seq(
        ("character", "slide_up", 0.0, 0.5, "ease_out"),
        ("icon", "bounce_in", 0.15, 0.45, "ease_out_back"),
        ("bubble", "scale_pop", 0.35, 0.35, "ease_out_back"),
        ("text_block", "fade", 0.55, 0.3, "linear"),
    ),
    "character_shake": _seq(
        ("character", "slide_up", 0.0, 0.5, "ease_out"),
        ("bubble", "scale_pop", 0.3, 0.4, "ease_out_back"),
        ("text_block", "fade", 0.5, 0.3, "linear"),
        ("icon", "bounce_in", 0.2, 0.4, "ease_out_back"),
    ),
    # 角色+信息类
    "character_first": _seq(
        ("character", "slide_up", 0.0, 0.5, "ease_out"),
        ("icon", "bounce_in", 0.5, 0.4, "ease_out_back"),
        ("bubble", "scale_pop", 0.6, 0.3, "ease_out_back"),
        ("text_block", "scale_in", 0.7, 0.4, "ease_out"),
    ),
    "info_emphasis": _seq(
        ("character", "slide_up", 0.0, 0.45, "ease_out"),
        ("text_block", "scale_in", 0.3, 0.5, "ease_out"),
        ("icon", "bounce_in", 0.4, 0.4, "ease_out_back"),
        ("bubble", "scale_pop", 0.5, 0.3, "ease_out_back"),
    ),
    "clock_tick": _seq(
        ("character", "slide_up", 0.0, 0.5, "ease_out"),
        ("icon", "bounce_in", 0.4, 0.4, "ease_out_back"),
        ("bubble", "scale_pop", 0.5, 0.3, "ease_out_back"),
        ("text_block", "fade", 0.6, 0.3, "linear"),
    ),
    # 标题卡类
    "title_word_by_word": _seq(
        ("text_block", "word_drop_in", 0.0, 0.8, "ease_out"),
    ),
    "title_scale_in": _seq(
        ("text_block", "scale_in", 0.0, 0.4, "ease_out"),
    ),
    "title_highlight": _seq(
        ("text_block", "fade", 0.0, 0.5, "linear"),
    ),
    # 退化
    "fade_only": _seq(),  # 无步骤，由调用方用整图 0.3s 淡入
}

STATIC_HOLD_MIN = 0.3
ANIMATION_WINDOW_RATIO = 0.8
COMPRESSION_RATIO_MIN = 0.5
FADE_ONLY_SEGMENT_MAX = 1.0


def get_template_for_image_type(image_type: str, template_override: str | None = None) -> str:
    if template_override and template_override in TEMPLATE_SEQUENCES:
        return template_override
    return DEFAULT_TEMPLATE_BY_IMAGE_TYPE.get(image_type or "", "fade_only") or "fade_only"


def _build_sequence_from_template(
    template: str,
    layers: list[dict],
) -> list[dict]:
    """
    根据模板与图层列表生成 sequence：[{layer, effect, start, duration, easing}, ...]。
    layers 含 background；sequence 只含前景层，用 layer id 引用。
    """
    steps = TEMPLATE_SEQUENCES.get(template) or []
    if not steps:
        return []
    # 按 type 找 layer id（每个 type 取第一个）
    by_type: dict[str, str] = {}
    for lay in layers:
        t = (lay.get("type") or "background").lower()
        if t == "background":
            continue
        if t not in by_type:
            by_type[t] = lay.get("id") or lay.get("type") or "layer"
    sequence: list[dict] = []
    for layer_type, effect, start, duration, easing in steps:
        lid = by_type.get(layer_type)
        if not lid:
            continue
        sequence.append({
            "layer": lid,
            "effect": effect,
            "start": start,
            "duration": duration,
            "easing": easing,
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
        return {
            "template": "fade_only",
            "overflow_action": "fade_only",
            "sequence": [],
            "total_animation_time": 0.3,
            "static_hold_time": max(STATIC_HOLD_MIN, segment_duration - 0.3),
            "overflow_message": "整图淡入",
        }

    sequence = _build_sequence_from_template(template, layers)
    if not sequence:
        return {
            "template": "fade_only",
            "overflow_action": "fade_only",
            "sequence": [],
            "total_animation_time": 0.3,
            "static_hold_time": max(STATIC_HOLD_MIN, segment_duration - 0.3),
            "overflow_message": "整图淡入",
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
