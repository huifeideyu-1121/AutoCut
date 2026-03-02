"""
Markdown 解析：提取纯文本与结构，供语义分段与 Whisper 对齐参考。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class MdBlock:
    """单个块：段落或标题。"""
    kind: str  # "heading" | "paragraph"
    level: int  # 标题级别 1-6，段落为 0
    text: str
    raw: str


def read_md(path: str | Path) -> str:
    """读取 Markdown 文件内容。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Markdown not found: {p}")
    return p.read_text(encoding="utf-8", errors="replace")


def parse_md(content: str) -> list[MdBlock]:
    """
    解析 Markdown，得到块列表（标题 + 段落）。
    用于后续语义分段时参考结构，以及对齐时按句拆分。
    """
    blocks: list[MdBlock] = []
    lines = content.splitlines()

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # 标题: # ... 或 ## ...
        m = re.match(r"^(#{1,6})\s+(.+)$", line)
        if m:
            level = len(m.group(1))
            text = _normalize_text(m.group(2))
            blocks.append(MdBlock(kind="heading", level=level, text=text, raw=line))
            i += 1
            continue

        # 空行
        if not stripped:
            i += 1
            continue

        # 段落：连续非空行合并
        para_lines = [stripped]
        i += 1
        while i < len(lines) and lines[i].strip():
            para_lines.append(lines[i].strip())
            i += 1
        text = _normalize_text(" ".join(para_lines))
        blocks.append(MdBlock(kind="paragraph", level=0, text=text, raw="\n".join(para_lines)))

    return blocks


def _normalize_text(s: str) -> str:
    """合并空白、去首尾。"""
    return " ".join(s.split()).strip()


def md_to_plain_sentences(content: str) -> list[str]:
    """
    将 Markdown 转为「按句拆分」的纯文本列表，用于与 Whisper 对齐。
    按 . ! ? 及换行拆分，保留顺序。
    """
    blocks = parse_md(content)
    sentences: list[str] = []
    for b in blocks:
        if not b.text:
            continue
        # 按句号、感叹号、问号拆分，保留末尾标点
        parts = re.split(r"(?<=[.!?])\s+", b.text)
        for p in parts:
            p = p.strip()
            if p:
                sentences.append(p)
    return sentences


def md_to_single_text(content: str) -> str:
    """整篇逐字稿合并为一段纯文本（去换行、多空格）。"""
    blocks = parse_md(content)
    return " ".join(b.text for b in blocks if b.text).strip()
