"""
EDL 组装：段 + 图片分配 → 完整 EDL（clip 级，无运镜仅静态图，转场随机，转场时长上限 40%）。
程序化动效：为每个 clip 写入 image_type（character/character_info/title_card/unknown）。
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .images import detect_image_style

# 转场类型
TRANSITION_TYPES = ["crossfade", "fade", "wipe", "zoom", "cut"]
# 默认转场时长（秒），cut=0
TRANSITION_DEFAULT_DURATION: dict[str, float] = {
    "crossfade": 0.5,
    "fade": 0.8,
    "wipe": 0.6,
    "zoom": 0.4,
    "cut": 0.0,
}


def _cap_transition_duration(clip_duration: float, requested: float) -> float:
    """转场时长不超过该 clip 时长的 40%。"""
    if requested <= 0:
        return 0.0
    return min(requested, clip_duration * 0.4)


def build_edl(
    segments: list[dict],
    assignments: list[list[int]],
    clip_timings: list[list[tuple[int, float, float]]],
    image_paths: list[Path],
    segment_texts: list[str] | None = None,
    match_infos: list[dict] | None = None,
    match_report: dict | None = None,
) -> dict:
    """
    组装 EDL。
    segments: [{"start_time","end_time","text"}, ...]
    assignments[i] = 段 i 的图片下标列表
    clip_timings[i] = 段 i 内各 clip 的 (image_idx, start, end) 列表
    image_paths: 图片路径列表（用于写回文件名）
    segment_texts: 可选，每段全文（用于 clip 内 text）；缺省用 segments[i].text
    match_infos: 可选，每段匹配信息 [{"match_method","match_score","match_status"}, ...]，用于写入 clip/segment
    match_report: 可选，{"success_rate_pct","need_confirm_count","order_warning"}，用于时间线顶部展示
    """
    if segment_texts is None:
        segment_texts = [s.get("text", "") for s in segments]
    edl_segments: list[dict] = []
    global_clip_id = 0

    for seg_idx, seg in enumerate(segments):
        seg_id = seg_idx + 1
        clips_timing = clip_timings[seg_idx] if seg_idx < len(clip_timings) else []
        seg_text = segment_texts[seg_idx] if seg_idx < len(segment_texts) else seg.get("text", "")
        seg_match = (match_infos[seg_idx] if match_infos and seg_idx < len(match_infos) else None) or {}

        clips = []
        for k, (img_idx, start, end) in enumerate(clips_timing):
            global_clip_id += 1
            duration = end - start

            # 无运镜，固定静态图
            ken_burns = {"type": "static"}

            # 转场：随机
            trans = random.choice(TRANSITION_TYPES)
            trans_dur = TRANSITION_DEFAULT_DURATION.get(trans, 0.5)
            trans_dur = _cap_transition_duration(duration, trans_dur)

            img_path = image_paths[img_idx]
            clip = {
                "clip_id": global_clip_id,
                "start_time": round(start, 2),
                "end_time": round(end, 2),
                "image": img_path.name,
                "image_path": str(img_path.resolve()),
                "text": seg_text[:100] if k == 0 else "",  # 预留字幕用
                "ken_burns": ken_burns,
                "transition_in": trans,
                "transition_duration": round(trans_dur, 2),
                "image_type": detect_image_style(img_path, use_image_hint=True),
            }
            if k == 0 and seg_match:
                if seg_match.get("image_index") is not None:
                    clip["image_index"] = seg_match["image_index"]
                if seg_match.get("match_method") is not None:
                    clip["match_method"] = seg_match["match_method"]
                if seg_match.get("match_score") is not None:
                    clip["match_score"] = seg_match["match_score"]
                if seg_match.get("match_status") is not None:
                    clip["match_status"] = seg_match["match_status"]
            clips.append(clip)

        seg_payload: dict = {
            "segment_id": seg_id,
            "start_time": round(seg["start_time"], 2),
            "end_time": round(seg["end_time"], 2),
            "text": seg.get("text", ""),
            "clips": clips,
        }
        if seg_match:
            seg_payload["match_method"] = seg_match.get("match_method")
            seg_payload["match_score"] = seg_match.get("match_score")
            seg_payload["match_status"] = seg_match.get("match_status")
        edl_segments.append(seg_payload)

    total_images = len(image_paths)
    used_indices = {idx for a in assignments for idx in a}
    unused_count = max(0, total_images - len(used_indices))

    out: dict = {
        "segments": edl_segments,
        "unused_image_count": unused_count,
    }
    if match_report:
        out["match_report"] = match_report
    return out


def edl_to_json(edl: dict) -> str:
    return json.dumps(edl, ensure_ascii=False, indent=2)
