"""
图片驱动分段：用图片数量与文件名文本驱动时间戳对齐，不再依赖 LLM。
流程：Whisper 词列表 + 图片文件名解析 → 文本-时间戳对齐 → 每图一段，片段时间连续无间隙。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .filename_match import parse_image_filename, _normalize_for_match
from .images import scan_image_folder


@dataclass
class ImageTextItem:
    """单张图片解析结果：序号、文本、路径。"""
    index: int | None
    text: str
    path: Path


def parse_image_folder(image_folder: str | Path) -> list[ImageTextItem]:
    """
    遍历图片文件夹，按文件名解析序号与文本，按序号排序。
    返回长度 = 图片数量的有序列表。
    """
    paths = scan_image_folder(image_folder)
    items: list[ImageTextItem] = []
    for p in paths:
        idx, text = parse_image_filename(p)
        items.append(ImageTextItem(index=idx, text=(text or "").strip(), path=p))
    # 按序号排序，无序号的放末尾
    items.sort(key=lambda x: (x.index is None, x.index if x.index is not None else 0))
    return items


def _build_whisper_char_to_time(words: list[dict]) -> tuple[str, list[tuple[int, int, float, float]]]:
    """
    将 Whisper 词列表拼成完整文本，并得到每个词在文本中的字符区间及其时间区间。
    返回 (full_text, [(char_start, char_end, t_start, t_end), ...])。
    """
    parts: list[str] = []
    ranges: list[tuple[int, int, float, float]] = []
    pos = 0
    for w in words:
        word = (w.get("word") or "").strip()
        if not word:
            continue
        s = float(w.get("start", 0))
        e = float(w.get("end", 0))
        start_char = pos
        pos += len(word)
        end_char = pos
        parts.append(word)
        ranges.append((start_char, end_char, s, e))
        pos += 1  # 空格
    full_text = " ".join(parts)
    return full_text, ranges


def _char_range_to_time(
    char_start: int, char_end: int,
    ranges: list[tuple[int, int, float, float]],
) -> tuple[float, float]:
    """根据字符区间 [char_start, char_end) 反查时间区间。"""
    if not ranges or char_end <= char_start:
        return 0.0, 0.0
    t_starts: list[float] = []
    t_ends: list[float] = []
    for (cs, ce, ts, te) in ranges:
        if ce <= char_start or cs >= char_end:
            continue
        overlap_start = max(cs, char_start)
        overlap_end = min(ce, char_end)
        if overlap_end <= overlap_start:
            continue
        # 按重叠比例插值
        seg_len = ce - cs
        if seg_len <= 0:
            continue
        ratio_start = (overlap_start - cs) / seg_len
        ratio_end = (overlap_end - cs) / seg_len
        t_starts.append(ts + ratio_start * (te - ts))
        t_ends.append(ts + ratio_end * (te - ts))
    if not t_starts:
        return ranges[0][2], ranges[-1][3] if ranges else (0.0, 0.0)
    return min(t_starts), max(t_ends)


def _find_best_match(
    needle: str,
    full_text: str,
    search_start: int,
    threshold: float = 0.5,
) -> tuple[float, int, int] | None:
    """
    在 full_text[search_start:] 中用 SequenceMatcher 找 needle 的最佳匹配位置。
    返回 (ratio, char_start, char_end) 或 None。
    """
    from difflib import SequenceMatcher
    if not needle or search_start >= len(full_text):
        return None
    haystack = full_text[search_start:]
    if not haystack:
        return None
    sm = SequenceMatcher(None, needle, haystack)
    best = sm.find_longest_match(0, len(needle), 0, len(haystack))
    if best.size == 0:
        # 无连续块则用 ratio 在滑动窗口上试
        best_ratio = 0.0
        best_a, best_b, best_size = 0, 0, 0
        step = max(1, len(needle) // 3)
        for b in range(0, len(haystack) - len(needle) + 1, step):
            sub = haystack[b : b + len(needle) + 20]
            r = SequenceMatcher(None, needle, sub).ratio()
            if r > best_ratio:
                best_ratio = r
                # 近似区间
                best_a, best_b, best_size = 0, b, len(needle)
        if best_ratio < threshold:
            return None
        return (best_ratio, search_start + best_b, search_start + best_b + best_size)
    ratio = best.size / max(len(needle), 1)
    if ratio < threshold:
        return None
    char_start = search_start + best.b
    char_end = search_start + best.b + best.size
    return (ratio, char_start, char_end)


def align_image_texts_to_whisper(
    words: list[dict],
    image_items: list[ImageTextItem],
    *,
    match_threshold: float = 0.5,
    audio_duration: float | None = None,
) -> list[dict]:
    """
    将图片文本列表按顺序与 Whisper 词序列对齐，得到每张图对应的 start_time / end_time。
    - 顺序约束：第 N 条文本的匹配起点在第 N-1 条匹配结束之后。
    - 匹配失败时按需求文档做插值/均分兜底。
    返回 list[dict]，每项含 start_time, end_time, text, image_path, image_index, match_score, match_status。
    """
    if not words:
        # 全部匹配失败兜底：均分
        if not image_items:
            return []
        dur = audio_duration or 1.0
        step = dur / len(image_items)
        return [
            {
                "start_time": round(i * step, 2),
                "end_time": round((i + 1) * step, 2),
                "text": it.text,
                "image_path": str(it.path),
                "image_index": it.index,
                "match_method": "image_driven",
                "match_score": 0.0,
                "match_status": "yellow",
            }
            for i, it in enumerate(image_items)
        ]

    full_text, ranges = _build_whisper_char_to_time(words)
    if not ranges:
        return align_image_texts_to_whisper([], image_items, audio_duration=audio_duration)

    total_duration = ranges[-1][3] - ranges[0][2] if ranges else 0.0
    if audio_duration is not None and audio_duration > 0:
        total_duration = audio_duration

    n = len(image_items)
    raw_matches: list[dict | None] = []
    search_start = 0

    for it in image_items:
        norm = _normalize_for_match(it.text)
        if not norm:
            raw_matches.append(None)
            continue
        hit = _find_best_match(norm, full_text, search_start, threshold=match_threshold)
        if hit is None:
            raw_matches.append(None)
            continue
        ratio, c_start, c_end = hit
        t_start, t_end = _char_range_to_time(c_start, c_end, ranges)
        search_start = c_end
        status = "green" if ratio >= 0.8 else "yellow" if ratio >= 0.5 else "red"
        raw_matches.append({
            "start_time": t_start,
            "end_time": t_end,
            "text": it.text,
            "image_path": str(it.path),
            "image_index": it.index,
            "match_method": "image_driven",
            "match_score": round(ratio, 2),
            "match_status": status,
        })

    # 兜底：为 None 的项分配时间
    out: list[dict] = []
    i = 0
    while i < n:
        m = raw_matches[i] if i < len(raw_matches) else None
        if m is not None:
            out.append(m)
            i += 1
            continue
        # 连续失败区间 [i, j)
        j = i
        while j < n and (raw_matches[j] if j < len(raw_matches) else None) is None:
            j += 1
        fail_count = j - i
        # 前一段的 end、后一段的 start
        t_after_prev = out[-1]["end_time"] if out else 0.0
        t_before_next = raw_matches[j]["start_time"] if j < n and raw_matches[j] is not None else total_duration
        gap = max(0, t_before_next - t_after_prev)
        if fail_count > 0 and gap > 0:
            step = gap / fail_count
            for k in range(fail_count):
                idx = i + k
                it = image_items[idx]
                out.append({
                    "start_time": round(t_after_prev + k * step, 2),
                    "end_time": round(t_after_prev + (k + 1) * step, 2),
                    "text": it.text,
                    "image_path": str(it.path),
                    "image_index": it.index,
                    "match_method": "image_driven",
                    "match_score": 0.0,
                    "match_status": "yellow",
                })
        else:
            # 单张失败或无间隙：给 1～2 秒
            for k in range(fail_count):
                idx = i + k
                it = image_items[idx]
                duration = min(2.0, gap / fail_count) if fail_count and gap > 0 else 1.0
                out.append({
                    "start_time": round(t_after_prev + k * duration, 2),
                    "end_time": round(t_after_prev + (k + 1) * duration, 2),
                    "text": it.text,
                    "image_path": str(it.path),
                    "image_index": it.index,
                    "match_method": "image_driven",
                    "match_score": 0.0,
                    "match_status": "yellow",
                })
        i = j

    # 强制衔接：end_time[i] = start_time[i+1]，并缩放使总时长 = total_duration
    if not out:
        return out
    total_span = out[-1]["end_time"] - out[0]["start_time"]
    if total_span <= 0:
        total_span = 1.0
    scale = total_duration / total_span
    t0 = out[0]["start_time"]
    for k in range(len(out)):
        out[k]["start_time"] = round(t0 + (out[k]["start_time"] - t0) * scale, 2)
        out[k]["end_time"] = round(t0 + (out[k]["end_time"] - t0) * scale, 2)
    for k in range(len(out) - 1):
        out[k]["end_time"] = out[k + 1]["start_time"]
    out[-1]["end_time"] = round(total_duration, 2)
    return out
