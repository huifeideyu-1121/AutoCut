"""
LLM 语义分段：将「每句话→时间范围」合并为语义片段（标准/按音频语义）。
V1：仅 OpenAI API，仅英文。
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Optional: load from env. 支持 OPENAI_API_KEY 或 FAL_KEY（fal.ai OpenRouter 兼容接口）
def _get_client():
    """返回 OpenAI 兼容的 client：优先 FAL_KEY（fal.ai），否则 OPENAI_API_KEY。"""
    try:
        from openai import OpenAI
    except ImportError:
        raise RuntimeError("openai package required. Install: pip install openai")

    fal_key = os.environ.get("FAL_KEY", "").strip()
    if fal_key:
        # fal.ai OpenRouter 兼容接口: https://fal.ai/models/openrouter/router/openai/v1/chat/completions/api
        return OpenAI(
            base_url="https://fal.run/openrouter/router/openai/v1",
            api_key="not-needed",
            default_headers={"Authorization": f"Key {fal_key}"},
        )
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if openai_key:
        return OpenAI(api_key=openai_key)
    raise RuntimeError("Set FAL_KEY (fal.ai) or OPENAI_API_KEY in env.")


def _get_default_model() -> str:
    """FAL 用 OpenRouter 模型 ID；OpenAI 用 gpt-4o-mini。"""
    if os.environ.get("FAL_KEY", "").strip():
        return os.environ.get("FAL_LLM_MODEL", "openai/gpt-4o-mini")
    return "gpt-4o-mini"


@dataclass
class SemanticSegment:
    start_time: float
    end_time: float
    text: str


def _call_openai_segment(sentences: list[dict]) -> list[list[int]]:
    """
    调用 OpenAI 兼容 API（含 fal.ai OpenRouter），返回分段结果：每组为句子索引列表。
    例如 [[0,1], [2], [3,4]] 表示第 0、1 句合并为一段，第 2 句单独，第 3、4 句合并。
    """
    client = _get_client()
    model = _get_default_model()
    lines = [f"{i+1}. {s['text']}" for i, s in enumerate(sentences)]
    text_block = "\n".join(lines)

    prompt = """You are given a numbered list of sentences from a single transcript (English). 
Group them into semantic segments: each segment should be one coherent topic or idea. 
Return ONLY a JSON array of arrays of sentence indices (1-based). Each inner array is one segment.
Example: if sentences 1,2 are one idea and 3 is another and 4,5 are one idea, return: [[1,2],[3],[4,5]]
Do not add any explanation. Only the JSON array."""

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You output only valid JSON. No markdown, no explanation."},
            {"role": "user", "content": f"{prompt}\n\nSentences:\n{text_block}"},
        ],
        temperature=0.2,
    )
    raw = (resp.choices[0].message.content or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```\w*\n?", "", raw)
        raw = re.sub(r"\n?```\s*$", "", raw)
    raw = raw.strip()
    indices_groups = json.loads(raw)
    n = len(sentences)
    # 转为 0-based，并过滤越界
    return [[max(0, min(int(x) - 1, n - 1)) for x in g] for g in indices_groups]


def _segment_by_fixed_size(sentences: list[dict], group_size: int = 2) -> list[SemanticSegment]:
    """无 API：按固定句数合并为片段（group_size 句为一段）。"""
    out: list[SemanticSegment] = []
    for i in range(0, len(sentences), group_size):
        chunk = sentences[i : i + group_size]
        if not chunk:
            continue
        start = chunk[0]["start_time"]
        end = chunk[-1]["end_time"]
        text = " ".join(s["text"] for s in chunk)
        out.append(SemanticSegment(start_time=start, end_time=end, text=text.strip()))
    return out


def segment_sentences(
    sentences: list[dict],
    *,
    use_openai: bool = True,
    fallback_group_size: int = 2,
    granularity: str = "standard",
) -> list[SemanticSegment]:
    """
    将带时间戳的句子列表合并为语义片段。
    sentences: [{"start_time", "end_time", "text"}, ...]（仅对齐成功的）
    use_openai: 若 True 且已设置 API Key，则用 LLM 做语义分段；否则用按句数合并。
    fallback_group_size: 无 API 时每段句数（默认 2）。
    granularity: "fine"（每句一段）/ "standard"（LLM 语义合并）/ "coarse"（粗放，多句合并为一段）。
    """
    if not sentences:
        return []

    if granularity == "fine":
        return [
            SemanticSegment(
                start_time=s["start_time"],
                end_time=s["end_time"],
                text=(s.get("text") or "").strip(),
            )
            for s in sentences
        ]

    if granularity == "coarse":
        size = max(1, fallback_group_size * 2)  # 粗放：更大段
        return _segment_by_fixed_size(sentences, group_size=min(size, 6))

    has_key = bool(os.environ.get("OPENAI_API_KEY", "").strip() or os.environ.get("FAL_KEY", "").strip())
    if use_openai and has_key:
        try:
            groups = _call_openai_segment(sentences)
        except Exception:
            groups = []
        if groups:
            out: list[SemanticSegment] = []
            for g in groups:
                if not g:
                    continue
                valid = [i for i in g if 0 <= i < len(sentences)]
                if not valid:
                    continue
                start = sentences[valid[0]]["start_time"]
                end = sentences[valid[-1]]["end_time"]
                text = " ".join(sentences[i]["text"] for i in valid)
                out.append(SemanticSegment(start_time=start, end_time=end, text=text.strip()))
            return out
    return _segment_by_fixed_size(sentences, fallback_group_size)
