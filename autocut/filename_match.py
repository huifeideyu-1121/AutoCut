"""
文件名文本匹配（优先级 1）+ 序号兜底（优先级 2）。
支持 Frame n - text、n_text、slide_n 等格式；文本预处理（语气词过滤、双源比对）；
返回 match_method / match_score / match_status 供 EDL 使用。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# 常见语气词（英文 + 中文），匹配时过滤
FILLER_WORDS = frozenset({
    "um", "uh", "like", "you know", "well", "so", "actually", "basically",
    "嗯", "啊", "那个", "就是", "然后", "就是说",
})


def _normalize_for_match(s: str) -> str:
    """归一化：小写、去标点、去多余空白、过滤语气词。"""
    if not s:
        return ""
    s = s.strip().lower()
    s = re.sub(r"[^\w\s]", "", s)
    words = s.split()
    words = [w for w in words if w and w not in FILLER_WORDS]
    return " ".join(words)


def parse_image_filename(path: Path) -> tuple[int | None, str]:
    """
    从文件名解析 (序号, 文本)。支持：
    - Frame 10 - You're apologizing.png
    - 10_You're apologizing.png
    - slide_10.png（无文本则 text 为空）
    - 10.png（仅序号）
    返回 (index, text)，解析不到序号则 index 为 None。
    """
    name = path.stem  # 无扩展名
    index: int | None = None
    text = ""

    # Frame 10 - text 或 Frame 10 - text part two
    m = re.match(r"^frame\s+(\d+)\s*[-–—:]\s*(.+)$", name, re.IGNORECASE)
    if m:
        index = int(m.group(1))
        text = m.group(2).strip()
        return index, text

    # 10_text 或 10_some_caption
    m = re.match(r"^(\d+)[_\s]+(.+)$", name)
    if m:
        index = int(m.group(1))
        text = m.group(2).replace("_", " ").strip()
        return index, text

    # slide_10 或 slide10
    m = re.match(r"^slide[_\-]?(\d+)$", name, re.IGNORECASE)
    if m:
        index = int(m.group(1))
        return index, text

    # 纯数字
    m = re.match(r"^(\d+)$", name)
    if m:
        index = int(m.group(1))
        return index, text

    # 尝试任意位置数字作为序号（如 prefix_10_suffix）
    m = re.search(r"\b(\d+)\b", name)
    if m:
        index = int(m.group(1))
        # 去掉数字部分当作文本
        text = re.sub(r"\b\d+\b", "", name).strip(" _-")
        if text:
            text = text.replace("_", " ").strip()
    return index, text


def _text_similarity(a: str, b: str) -> float:
    """0~1 相似度，基于 SequenceMatcher。"""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    from difflib import SequenceMatcher
    return SequenceMatcher(None, a, b).ratio()


def _keyword_overlap_ratio(segment_norm: str, image_norm: str) -> float:
    """
    关键实词重叠率：两段归一化文本的词语集合交集占比（以 segment 为分母）。
    PRD：关键词命中 ≥ 60% 可辅助判定匹配。
    """
    if not segment_norm:
        return 1.0
    seg_words = set(w for w in segment_norm.split() if len(w) > 1 and w not in FILLER_WORDS)
    img_words = set(w for w in image_norm.split() if len(w) > 1 and w not in FILLER_WORDS)
    if not seg_words:
        return 1.0
    return len(seg_words & img_words) / len(seg_words)


def _check_order_warning(img_order_used: list[int | None]) -> str | None:
    """
    检查序号是否大致递增。超过 20% 大幅乱序时返回警告文案。
    img_order_used: 按段顺序的 image_index 列表（None 表示该段无序号）。
    """
    valid = [(i, v) for i, v in enumerate(img_order_used) if v is not None]
    if len(valid) < 2:
        return None
    inversions = 0
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            if valid[i][1] > valid[j][1]:
                inversions += 1
    total_pairs = len(valid) * (len(valid) - 1) // 2
    if total_pairs <= 0:
        return None
    if inversions / total_pairs > 0.2:
        return f"序号乱序较多（约 {inversions} 处逆序），建议检查图片与片段对应关系。"
    return None


@dataclass
class SegmentMatchInfo:
    """单段匹配结果：分配到的图片下标、匹配方式、分数、状态。"""
    image_indices: list[int]  # 该段分配的图片下标列表（通常 1 个）
    match_method: str  # filename_text | index_fallback
    match_score: float
    match_status: str  # green | yellow | red
    image_index: int | None = None  # 文件名解析出的序号（如 Frame 10 的 10），供 EDL 写入


def assign_by_filename_text(
    segments: list[dict],
    image_paths: list[Path],
    *,
    threshold: float = 0.5,
    text_source: list[str] | None = None,
    exclusive: bool = True,
    keyword_overlap_min: float = 0.6,
) -> tuple[list[list[int]], list[SegmentMatchInfo], int, str | None]:
    """
    优先级 1：文件名文本匹配；优先级 2：序号顺序兜底。
    segments: [{"start_time","end_time","text"}, ...]
    image_paths: 已按自然排序的图片路径。
    threshold: 文本匹配阈值，≥ 此值才认为匹配成功；用户可微调 0.3~0.8。
    text_source: 可选，与 segments[i].text 双源比对时取高分（Markdown 原文 + Whisper 转写）。
    exclusive: True=独占（每张图只用一次），False=贪心（每张图可重复使用）。
    keyword_overlap_min: 关键实词重叠率 ≥ 此值且相似度≥0.3 时也可判定匹配，默认 0.6。
    返回: (assignments, match_infos, unused_count, order_warning)
    """
    n_seg = len(segments)
    n_img = len(image_paths)
    if n_seg == 0 or n_img == 0:
        return (
            [[]] * n_seg if segments else [],
            [],
            n_img,
            None,
        )

    # 解析每张图的 (index, normalized_text)
    parsed: list[tuple[int | None, str]] = []
    for p in image_paths:
        idx, text = parse_image_filename(p)
        parsed.append((idx, _normalize_for_match(text)))

    # 为每段准备待比对文本（双源：Markdown 原文 + 可选 Whisper/原文）
    def segment_texts_for_match(i: int) -> list[str]:
        t = (segments[i].get("text") or "").strip()
        out = [_normalize_for_match(t)] if t else []
        if text_source and i < len(text_source) and text_source[i]:
            out.append(_normalize_for_match(text_source[i].strip()))
        return out or [""]

    assignments: list[list[int]] = []
    match_infos: list[SegmentMatchInfo] = []
    used_img: set[int] = set()
    img_order_used: list[int | None] = []
    index_fallback_cursor = 0  # 贪心时序号兜底按路径顺序推进

    for seg_idx in range(n_seg):
        seg_texts = segment_texts_for_match(seg_idx)
        best_img_idx: int | None = None
        best_score = -1.0
        best_method = "index_fallback"

        # 优先级 1：文件名文本匹配（可选：关键词重叠率辅助）
        for img_idx in range(n_img):
            if exclusive and img_idx in used_img:
                continue
            _, img_text = parsed[img_idx]
            if not img_text:
                continue
            for st in seg_texts:
                if not st:
                    continue
                score = _text_similarity(st, img_text)
                # PRD：关键词命中 ≥ 60% 也可判定匹配成功
                kw_ratio = _keyword_overlap_ratio(st, img_text)
                if score >= threshold and score > best_score:
                    best_score = score
                    best_img_idx = img_idx
                    best_method = "filename_text"
                elif kw_ratio >= keyword_overlap_min and score >= 0.3 and score > best_score:
                    best_score = max(score, 0.5)
                    best_img_idx = img_idx
                    best_method = "filename_text"

        primary_image_index: int | None = None
        if best_img_idx is not None:
            assignments.append([best_img_idx])
            if exclusive:
                used_img.add(best_img_idx)
            img_index_val, _ = parsed[best_img_idx]
            primary_image_index = img_index_val
            img_order_used.append(img_index_val)
            score_for_status = best_score
        else:
            # 优先级 2：序号兜底
            if exclusive:
                next_idx = None
                for j in range(n_img):
                    if j not in used_img:
                        next_idx = j
                        break
                if next_idx is not None:
                    assignments.append([next_idx])
                    used_img.add(next_idx)
                    primary_image_index = parsed[next_idx][0]
                    img_order_used.append(primary_image_index)
                    score_for_status = 0.5
                    best_method = "index_fallback"
                else:
                    prev = assignments[-1][0] if assignments else 0
                    assignments.append([prev])
                    primary_image_index = parsed[prev][0] if prev < len(parsed) else None
                    img_order_used.append(primary_image_index)
                    score_for_status = 0.0
                    best_method = "index_fallback"
            else:
                # 贪心：按路径顺序取下一张
                next_idx = index_fallback_cursor % n_img
                index_fallback_cursor += 1
                assignments.append([next_idx])
                primary_image_index = parsed[next_idx][0]
                img_order_used.append(primary_image_index)
                score_for_status = 0.5
                best_method = "index_fallback"

        # match_status: green ≥0.8 且序号正确；yellow 0.5~0.8 或轻微乱序；red <0.5 或严重乱序
        if score_for_status >= 0.8:
            status = "green"
        elif score_for_status >= 0.5:
            status = "yellow"
        else:
            status = "red"
        match_infos.append(SegmentMatchInfo(
            image_indices=assignments[-1],
            match_method=best_method,
            match_score=round(score_for_status, 2),
            match_status=status,
            image_index=primary_image_index,
        ))

    unused_count = n_img - len(used_img) if exclusive else 0
    order_warning = _check_order_warning(img_order_used)
    return assignments, match_infos, max(0, unused_count), order_warning


def detect_naming_mode(image_paths: list[Path], sample_size: int = 5) -> str:
    """
    采样前 N 张检测命名模式。返回 "filename_text" | "index_only" | "unknown"。
    """
    if not image_paths:
        return "unknown"
    sample = image_paths[: min(sample_size, len(image_paths))]
    has_text = any(parse_image_filename(p)[1] for p in sample)
    has_index = any(parse_image_filename(p)[0] is not None for p in sample)
    if has_text:
        return "filename_text"
    if has_index:
        return "index_only"
    return "unknown"
