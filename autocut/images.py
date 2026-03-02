"""
图片扫描：单文件夹按文件名自然排序，返回有序路径列表。
可选：命名模式检测、图片风格类型检测（基于文件名关键词，供动效策略参考）。
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

# 支持的图片扩展名（小写）
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

# 文件名关键词 → 风格类型（PRD：角色类 / 标题卡类 / 混合）
STYLE_KEYWORDS_TITLE = frozenset({"title", "标题", "heading", "cover", "封面", "slide", "标题卡"})
STYLE_KEYWORDS_CHARACTER = frozenset({"frame", "character", "角色", "stick", "火柴人", "comic"})


def _natural_sort_key(path: Path) -> tuple:
    """自然排序：数字按数值比较。"""
    name = path.name
    parts = re.split(r"(\d+)", name.lower())
    return tuple(int(p) if p.isdigit() else p for p in parts if p)


def scan_image_folder(folder: str | Path) -> list[Path]:
    """
    扫描单文件夹内图片，按文件名自然排序。
    返回 Path 列表，顺序即 PRD 规定的「图片顺序」。
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder}")

    paths = [
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    paths.sort(key=_natural_sort_key)
    return paths


def detect_image_style(
    path: str | Path,
    use_image_hint: bool = False,
) -> Literal["character", "character_info", "title_card", "unknown"]:
    """
    图片类型识别（程序化动效引擎用）。第一版以文件名+简单规则为主，可选图像启发。
    PRD：只做三类 character / character_info / title_card。
    use_image_hint: 为 True 时读图做轻量启发（对比度、连通域比例），辅助修正 unknown。
    """
    p = Path(path)
    name = p.stem.lower().replace("_", " ").replace("-", " ")
    words = set(re.findall(r"[a-z\u4e00-\u9fff]+", name))
    if words & STYLE_KEYWORDS_TITLE and not (words & STYLE_KEYWORDS_CHARACTER):
        return "title_card"
    if words & STYLE_KEYWORDS_CHARACTER:
        if any(w in name for w in ("hour", "later", "minute", "second", "info", "信息")):
            return "character_info"
        return "character"
    # 仅当结果为 unknown 且开启图像启发时，用图像辅助
    if use_image_hint and p.is_file():
        hint = _image_hint_type(p)
        if hint != "unknown":
            return hint
    return "unknown"


def _image_hint_type(path: Path) -> Literal["character", "character_info", "title_card", "unknown"]:
    """
    轻量图像启发：高对比度简笔画中，大面积文字区域→标题卡；细长连通域多→角色。
    不保证准确，仅作 filename 为 unknown 时的辅助。
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return "unknown"
    try:
        img = cv2.imread(str(path))
        if img is None:
            return "unknown"
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        h, w = bin_img.shape
        area = h * w
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_img)
        if num_labels <= 1:
            return "unknown"
        # 忽略背景（通常最大）
        sizes = [(stats[i, cv2.CC_STAT_AREA], i) for i in range(1, num_labels)]
        sizes.sort(reverse=True)
        if not sizes:
            return "unknown"
        largest_pct = sizes[0][0] / area
        # 大面积单一前景多为标题卡（整块文字）
        if largest_pct > 0.3 and len(sizes) <= 3:
            return "title_card"
        # 多个中等/小连通域：可能是角色+气泡+图标
        long_thin_count = 0
        for (a, idx) in sizes[: min(8, len(sizes))]:
            if a < 50:
                continue
            x, y, ww, hh = stats[idx, cv2.CC_STAT_LEFT], stats[idx, cv2.CC_STAT_TOP], stats[idx, cv2.CC_STAT_WIDTH], stats[idx, cv2.CC_STAT_HEIGHT]
            if max(ww, hh) / (min(ww, hh) + 1e-6) > 2.5 and a / area < 0.15:
                long_thin_count += 1
        if long_thin_count >= 2:
            return "character"
        return "unknown"
    except Exception:
        return "unknown"


def scan_image_folder_with_meta(
    folder: str | Path,
    sample_size: int = 5,
    detect_style: bool = False,
) -> tuple[list[Path], dict]:
    """
    扫描图片并返回命名模式等元信息（供 UI 或 pipeline 选匹配策略用）。
    返回 (paths, meta)，meta 含: naming_mode（filename_text | index_only | unknown）, styles（仅当 detect_style=True 时为 list[str]）。
    """
    paths = scan_image_folder(folder)
    try:
        from .filename_match import detect_naming_mode
        naming_mode = detect_naming_mode(paths, sample_size=sample_size)
    except Exception:
        naming_mode = "unknown"
    meta: dict = {"naming_mode": naming_mode}
    if detect_style and paths:
        meta["styles"] = [detect_image_style(p) for p in paths]
    return paths, meta
