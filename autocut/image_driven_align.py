"""
图片驱动分段：用图片数量与文件名文本驱动时间戳对齐，不再依赖 LLM。
流程：Whisper 词列表 + 图片文件名解析 → 文本-时间戳对齐 → 静音检测精修边界 → 每图一段。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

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
    将 Whisper 词列表拼成归一化文本（小写、去标点），并得到每个词在文本中的字符区间及其时间区间。
    归一化与 _normalize_for_match 保持一致，确保匹配时大小写/标点不造成偏差。
    返回 (normalized_full_text, [(char_start, char_end, t_start, t_end), ...])。
    """
    parts: list[str] = []
    ranges: list[tuple[int, int, float, float]] = []
    pos = 0
    for w in words:
        word = (w.get("word") or "").strip()
        if not word:
            continue
        # 归一化：小写 + 去标点，与 _normalize_for_match 对齐
        norm_word = re.sub(r"[^\w\s]", "", word.lower()).strip()
        if not norm_word:
            continue
        s = float(w.get("start", 0))
        e = float(w.get("end", 0))
        start_char = pos
        pos += len(norm_word)
        end_char = pos
        parts.append(norm_word)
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
    search_end: int | None = None,
    threshold: float = 0.5,
) -> tuple[float, int, int] | None:
    """
    在 full_text[search_start:search_end] 中找 needle 的最佳匹配。
    search_end: 搜索上界，防止短词跳跃到文本远端。
    返回 (ratio, char_start, char_end) 或 None。
    """
    from difflib import SequenceMatcher
    if search_end is None:
        search_end = len(full_text)
    search_end = min(search_end, len(full_text))
    if not needle or search_start >= search_end:
        return None
    haystack = full_text[search_start:search_end]
    if not haystack:
        return None

    # 短词（≤6 字符）：优先精确子串匹配（取第一次出现），避免歧义
    if len(needle) <= 6:
        idx = haystack.find(needle)
        if idx >= 0:
            return (1.0, search_start + idx, search_start + idx + len(needle))
        # 精确匹配失败，降级到模糊匹配

    sm = SequenceMatcher(None, needle, haystack)
    best = sm.find_longest_match(0, len(needle), 0, len(haystack))
    if best.size == 0:
        best_ratio = 0.0
        best_b, best_size = 0, 0
        step = max(1, len(needle) // 3)
        for b in range(0, max(1, len(haystack) - len(needle) + 1), step):
            sub = haystack[b : b + len(needle) + 20]
            r = SequenceMatcher(None, needle, sub).ratio()
            if r > best_ratio:
                best_ratio = r
                best_b, best_size = b, len(needle)
        if best_ratio < threshold:
            return None
        return (best_ratio, search_start + best_b, search_start + best_b + best_size)
    ratio = best.size / max(len(needle), 1)
    if ratio < threshold:
        return None
    char_start = search_start + best.b
    char_end = search_start + best.b + best.size
    return (ratio, char_start, char_end)


def _detect_silence_gaps(
    audio_path: str | Path,
    min_silence_ms: int = 60,
) -> list[tuple[float, float]]:
    """
    从音频文件检测静默间隙（自适应阈值）。
    返回 [(gap_start_sec, gap_end_sec), ...] 按时间排序。
    """
    try:
        from pydub import AudioSegment
        audio = AudioSegment.from_file(str(audio_path))
        samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
        if audio.channels > 1:
            samples = samples.reshape(-1, audio.channels).mean(axis=1)
        sample_rate = audio.frame_rate
    except Exception:
        return []

    # 计算短时 RMS 能量（10ms 窗口）
    window_ms = 10
    window_samples = max(1, sample_rate * window_ms // 1000)
    n_windows = len(samples) // window_samples
    if n_windows == 0:
        return []

    rms = np.zeros(n_windows, dtype=np.float32)
    for i in range(n_windows):
        chunk = samples[i * window_samples : (i + 1) * window_samples]
        rms[i] = np.sqrt(np.mean(chunk ** 2) + 1e-10)

    # 自适应阈值：取能量分布的低 15% 分位和高 85% 分位
    # 静默阈值 = 低分位 + (高分位 - 低分位) * 0.15
    p15 = np.percentile(rms, 15)
    p85 = np.percentile(rms, 85)
    threshold = p15 + (p85 - p15) * 0.15
    is_silent = rms < threshold

    # 合并连续静默窗口为间隙
    gaps: list[tuple[float, float]] = []
    min_windows = max(1, min_silence_ms // window_ms)
    in_gap = False
    gap_start = 0
    count = 0

    for i, silent in enumerate(is_silent):
        if silent:
            if not in_gap:
                gap_start = i
                in_gap = True
            count += 1
        else:
            if in_gap and count >= min_windows:
                t_start = gap_start * window_samples / sample_rate
                t_end = i * window_samples / sample_rate
                gaps.append((round(t_start, 3), round(t_end, 3)))
            in_gap = False
            count = 0

    if in_gap and count >= min_windows:
        t_start = gap_start * window_samples / sample_rate
        t_end = n_windows * window_samples / sample_rate
        gaps.append((round(t_start, 3), round(t_end, 3)))

    return gaps


def _snap_boundaries_to_silence_semantic(
    segments: list[dict],
    gaps: list[tuple[float, float]],
    own_ends: list[float],
    search_forward: float = 0.8,
    search_backward: float = 0.3,
) -> None:
    """
    语义感知的边界精修。就地修改 segments。
    搜索范围限定在 [own_end - search_backward, boundary + search_forward]，
    确保间隙位于当前帧结尾附近（不会跳到其他句子的间隙）。
    评分：间隙越长越好，离 own_end 越近越好。
    """
    if not gaps or len(segments) < 2:
        return

    for k in range(len(segments) - 1):
        boundary = segments[k]["end_time"]
        own_end = own_ends[k] if k < len(own_ends) else boundary

        # 搜索窗口：围绕当前帧的语义结束点
        win_start = own_end - search_backward
        win_end = boundary + search_forward

        best_gap = None
        best_score = -1.0

        for g_start, g_end in gaps:
            g_mid = (g_start + g_end) / 2
            if g_mid < win_start or g_mid > win_end:
                continue
            gap_dur = g_end - g_start
            dist = abs(g_mid - own_end)
            score = gap_dur / (dist + 0.05)
            if score > best_score:
                best_score = score
                best_gap = (g_start, g_end)

        if best_gap is not None:
            g_mid = round((best_gap[0] + best_gap[1]) / 2, 2)
            # 不允许间隙中点早于 own_end（不截断当前帧的尾音）
            g_mid = max(g_mid, round(own_end, 2))
            segments[k]["end_time"] = g_mid
            segments[k + 1]["start_time"] = g_mid


def _fix_duration_anomalies(out: list[dict], total_duration: float) -> None:
    """
    后处理：修复过短（< 0.1s）和过长（> 期望的 4 倍）的片段。
    从过长片段借时间给相邻过短片段，保证每个片段至少有合理的最小时长。
    """
    n = len(out)
    if n <= 1:
        return

    avg_dur = total_duration / n
    min_dur = max(0.3, avg_dur * 0.15)
    max_dur = avg_dur * 4

    for _pass in range(3):
        changed = False
        for k in range(n):
            dur = out[k]["end_time"] - out[k]["start_time"]

            if dur < min_dur and k > 0:
                # 从前一个片段借时间
                prev_dur = out[k - 1]["end_time"] - out[k - 1]["start_time"]
                need = min_dur - dur
                donate = min(need, max(0, prev_dur - min_dur))
                if donate > 0.01:
                    new_boundary = round(out[k - 1]["end_time"] - donate, 2)
                    out[k - 1]["end_time"] = new_boundary
                    out[k]["start_time"] = new_boundary
                    changed = True

            dur = out[k]["end_time"] - out[k]["start_time"]
            if dur > max_dur and k < n - 1:
                # 时间过长，检查后面是否有被挤压的片段
                next_dur = out[k + 1]["end_time"] - out[k + 1]["start_time"]
                if next_dur < min_dur:
                    excess = dur - avg_dur
                    donate = min(excess * 0.5, avg_dur)
                    if donate > 0.1:
                        new_boundary = round(out[k]["start_time"] + avg_dur, 2)
                        new_boundary = min(new_boundary, out[k]["end_time"] - min_dur)
                        out[k]["end_time"] = new_boundary
                        out[k + 1]["start_time"] = new_boundary
                        changed = True

        # 修复连续过短段：从长段均分
        for k in range(n):
            dur = out[k]["end_time"] - out[k]["start_time"]
            if dur >= min_dur:
                continue
            # 找到前面最近的长段
            for j in range(k - 1, -1, -1):
                j_dur = out[j]["end_time"] - out[j]["start_time"]
                if j_dur > avg_dur * 2:
                    total_short = k - j
                    available = j_dur - avg_dur
                    per_short = available / total_short
                    if per_short >= min_dur:
                        base = round(out[j]["start_time"] + avg_dur, 2)
                        for m in range(j, k + 1):
                            out[m]["end_time"] = round(base + (m - j) * per_short, 2) if m < k else out[m]["end_time"]
                            if m > j:
                                out[m]["start_time"] = out[m - 1]["end_time"]
                        changed = True
                    break

        if not changed:
            break


def _two_pass_match(
    norms: list[str],
    image_items: list[ImageTextItem],
    full_text: str,
    ranges: list[tuple[int, int, float, float]],
    text_len: int,
    cum_lens: list[int],
    total_text_len: int,
    match_threshold: float,
    margin: int,
) -> list[dict | None]:
    """
    两遍匹配 + 回溯：
    Pass 1: 高置信度（≥0.8）线性扫描建立锚点，这些锚点是可信的文本-时间对应关系。
    Pass 2: 在相邻锚点约束的文本区间内，对未匹配图片重新搜索。
            连续失败 ≥3 次时触发回溯：从上次成功位置放宽阈值重试。
    """
    n = len(image_items)
    raw_matches: list[dict | None] = [None] * n

    ANCHOR_THRESHOLD = 0.8
    BACKTRACK_CONSECUTIVE = 3
    BACKTRACK_THRESHOLD_DELTA = 0.15

    # ---- Pass 1: 高置信锚点 ----
    anchors: list[tuple[int, int, int]] = []  # (image_idx, c_start, c_end)
    search_start = 0

    for i in range(n):
        norm = norms[i]
        if not norm:
            continue
        expected_end_ratio = cum_lens[i] / total_text_len
        expected_pos = int(expected_end_ratio * text_len)
        search_end = min(text_len, expected_pos + margin)
        search_end = max(search_end, search_start + len(norm) + 50)

        hit = _find_best_match(norm, full_text, search_start, search_end, threshold=ANCHOR_THRESHOLD)
        if hit is not None:
            ratio, c_start, c_end = hit
            t_start, t_end = _char_range_to_time(c_start, c_end, ranges)
            search_start = c_end
            raw_matches[i] = {
                "start_time": t_start,
                "end_time": t_end,
                "text": image_items[i].text,
                "image_path": str(image_items[i].path),
                "image_index": image_items[i].index,
                "match_method": "image_driven",
                "match_score": round(ratio, 2),
                "match_status": "green",
            }
            anchors.append((i, c_start, c_end))

    # ---- Pass 2: 锚点间精细匹配（含回溯） ----
    anchor_points = [(-1, 0, 0)] + anchors + [(n, text_len, text_len)]

    for a_idx in range(len(anchor_points) - 1):
        prev_anchor = anchor_points[a_idx]
        next_anchor = anchor_points[a_idx + 1]

        gap_images = [
            i for i in range(prev_anchor[0] + 1, next_anchor[0])
            if raw_matches[i] is None
        ]
        if not gap_images:
            continue

        region_start = prev_anchor[2]
        region_end = next_anchor[1] if next_anchor[0] < n else text_len
        if region_end <= region_start:
            region_end = min(text_len, region_start + margin)

        search_cursor = region_start
        consecutive_failures = 0
        last_success_cursor = region_start

        for img_i in gap_images:
            norm = norms[img_i]
            if not norm:
                continue

            hit = _find_best_match(
                norm, full_text, search_cursor, region_end, threshold=match_threshold,
            )

            if hit is None:
                consecutive_failures += 1
                if consecutive_failures >= BACKTRACK_CONSECUTIVE:
                    backtrack_th = max(0.3, match_threshold - BACKTRACK_THRESHOLD_DELTA)
                    hit = _find_best_match(
                        norm, full_text, last_success_cursor, region_end,
                        threshold=backtrack_th,
                    )
                    if hit is not None:
                        consecutive_failures = 0

            if hit is not None:
                ratio, c_start, c_end = hit
                t_start, t_end = _char_range_to_time(c_start, c_end, ranges)
                search_cursor = c_end
                last_success_cursor = c_end
                consecutive_failures = 0
                status = "green" if ratio >= 0.8 else "yellow" if ratio >= 0.5 else "red"
                raw_matches[img_i] = {
                    "start_time": t_start,
                    "end_time": t_end,
                    "text": image_items[img_i].text,
                    "image_path": str(image_items[img_i].path),
                    "image_index": image_items[img_i].index,
                    "match_method": "image_driven",
                    "match_score": round(ratio, 2),
                    "match_status": status,
                }

    return raw_matches


def align_image_texts_to_whisper(
    words: list[dict],
    image_items: list[ImageTextItem],
    *,
    match_threshold: float = 0.5,
    audio_duration: float | None = None,
    audio_path: str | Path | None = None,
) -> list[dict]:
    """
    将图片文本列表按顺序与 Whisper 词序列对齐，得到每张图对应的 start_time / end_time。
    - 顺序约束：第 N 条文本的匹配起点在第 N-1 条匹配结束之后。
    - 匹配失败时按需求文档做插值/均分兜底。
    - audio_path: 可选，提供后用静音检测精修片段边界。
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
    text_len = len(full_text)

    # 计算每帧在转录文本中的期望位置（基于累积文本长度比例）
    norms = [_normalize_for_match(it.text) for it in image_items]
    cum_lens = []
    cum = 0
    for nm in norms:
        cum += max(len(nm), 1)
        cum_lens.append(cum)
    total_text_len = cum_lens[-1] if cum_lens else 1

    margin = max(text_len // 7, 200)
    raw_matches = _two_pass_match(
        norms, image_items, full_text, ranges, text_len,
        cum_lens, total_text_len, match_threshold, margin,
    )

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
        t_after_prev = out[-1]["end_time"] if out else 0.0
        t_before_next = raw_matches[j]["start_time"] if j < n and raw_matches[j] is not None else total_duration
        gap = max(0, t_before_next - t_after_prev)
        if fail_count > 0 and gap > 0:
            # 按文本长度加权分配时间（长句子分配更多时间）
            text_lens = [max(len(norms[i + k]), 1) for k in range(fail_count)]
            total_tl = sum(text_lens)
            cursor = t_after_prev
            for k in range(fail_count):
                idx = i + k
                it = image_items[idx]
                portion = gap * text_lens[k] / total_tl
                out.append({
                    "start_time": round(cursor, 2),
                    "end_time": round(cursor + portion, 2),
                    "text": it.text,
                    "image_path": str(it.path),
                    "image_index": it.index,
                    "match_method": "image_driven",
                    "match_score": 0.0,
                    "match_status": "yellow",
                })
                cursor += portion
        else:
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

    if not out:
        return out

    # 使用 Whisper 原始时间戳（不做全局缩放，避免系统性偏差）
    out[0]["start_time"] = 0.0
    out[-1]["end_time"] = round(total_duration, 2)

    # 语义感知边界计算
    own_ends = [round(out[k]["end_time"], 2) for k in range(len(out))]
    for k in range(len(out) - 1):
        own_end = own_ends[k]
        next_start = round(out[k + 1]["start_time"], 2)
        boundary = round(max(own_end, next_start), 2)
        out[k]["end_time"] = boundary
        out[k + 1]["start_time"] = boundary
    out[-1]["end_time"] = round(total_duration, 2)

    # 异常时长修正：检测过长/过短片段，重新分配时间
    _fix_duration_anomalies(out, total_duration)

    # 静音检测精修
    if audio_path:
        gaps = _detect_silence_gaps(audio_path)
        if gaps:
            _snap_boundaries_to_silence_semantic(
                out, gaps, own_ends, search_forward=0.8, search_backward=0.3,
            )

    return out
