"""
Whisper 转写 + 与 Markdown 逐字稿对齐。
V1：仅英文；对齐失败则跳过该句，输出「每句话 → 时间范围」JSON。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .parse_md import read_md, md_to_plain_sentences


@dataclass
class AlignedSentence:
    """对齐后的一句：来自逐字稿，带时间范围。"""
    start_time: float
    end_time: float
    text: str
    aligned: bool  # 是否成功对齐（False 表示被跳过）


@dataclass
class AlignmentResult:
    """对齐结果：可序列化为验收用 JSON。"""
    sentences: list[AlignedSentence] = field(default_factory=list)
    skipped_indices: list[int] = field(default_factory=list)  # 未对齐的逐字稿句索引
    whisper_segments: list[dict[str, Any]] = field(default_factory=list)  # 原始 Whisper 段，便于调试

    def to_json(self) -> str:
        """输出「每句话 → 时间范围」的 JSON（仅含成功对齐的；跳过的不写入时间）。"""
        out = []
        for s in self.sentences:
            if s.aligned:
                out.append({
                    "start_time": round(s.start_time, 2),
                    "end_time": round(s.end_time, 2),
                    "text": s.text,
                })
            # 未对齐的可在上层根据 skipped_indices 处理，这里为简洁只输出对齐的
        return json.dumps(out, ensure_ascii=False, indent=2)

    def to_dict(self) -> dict:
        """完整结构，含 skipped 与原始 segments 便于调试。"""
        return {
            "sentences": [
                {
                    "start_time": s.start_time,
                    "end_time": s.end_time,
                    "text": s.text,
                    "aligned": s.aligned,
                }
                for s in self.sentences
            ],
            "skipped_indices": self.skipped_indices,
            "whisper_segments": self.whisper_segments,
        }


def _normalize(s: str) -> str:
    """归一化文本便于比较：小写、去标点外空白。"""
    s = s.strip().lower()
    s = re.sub(r"[^\w\s]", "", s)
    return " ".join(s.split())


def _whisper_transcribe(audio_path: str | Path, model_size: str = "base") -> list[dict]:
    """调用 Whisper，返回带 start/end/text/words 的 segments。"""
    project_root = Path(__file__).resolve().parent.parent
    download_root = project_root / ".cache" / "whisper"
    download_root.mkdir(parents=True, exist_ok=True)
    try:
        import whisper
    except ImportError:
        raise RuntimeError("openai-whisper required. Install: pip install openai-whisper")

    model = whisper.load_model(model_size, download_root=str(download_root))
    result = model.transcribe(
        str(audio_path),
        language="en",
        word_timestamps=True,
        verbose=False,
    )
    segments = result.get("segments") or []
    out = []
    for s in segments:
        seg = {
            "start": s["start"],
            "end": s["end"],
            "text": (s.get("text") or "").strip(),
        }
        if "words" in s and s["words"]:
            seg["words"] = [
                {"word": (w.get("word") or "").strip(), "start": w["start"], "end": w["end"]}
                for w in s["words"] if w.get("word", "").strip()
            ]
        out.append(seg)
    return out


def _segments_to_word_list(segments: list[dict]) -> list[dict]:
    """
    从 segments 提取词级时间戳列表。
    优先使用 Whisper 原生 word_timestamps；无词级数据时回退到 segment 内线性插值。
    """
    out: list[dict] = []
    for seg in segments:
        words_data = seg.get("words")
        if words_data:
            for w in words_data:
                word_text = (w.get("word") or "").strip()
                if word_text:
                    out.append({"word": word_text, "start": w["start"], "end": w["end"]})
            continue
        # 回退：无词级数据时线性插值
        text = (seg.get("text") or "").strip()
        s, e = seg.get("start", 0.0), seg.get("end", 0.0)
        if not text:
            continue
        words_in_seg = text.split()
        if not words_in_seg:
            continue
        n = len(words_in_seg)
        duration = max(0, e - s)
        step = duration / n if n else 0
        for i, w in enumerate(words_in_seg):
            w_start = s + i * step
            w_end = s + (i + 1) * step if i < n - 1 else e
            out.append({"word": w, "start": w_start, "end": w_end})
    return out


def transcribe_audio_to_words(
    audio_path: str | Path,
    model_size: str = "base",
) -> list[dict]:
    """
    转写音频为带时间戳的词列表，供图片驱动分段对齐使用。
    返回 [{"word": str, "start": float, "end": float}, ...]。
    启用 word_timestamps=True 获取 Whisper 原生词级时间戳。
    """
    segments = _whisper_transcribe(audio_path, model_size=model_size)
    return _segments_to_word_list(segments)


def align_whisper_to_transcript(
    whisper_segments: list[dict],
    transcript_sentences: list[str],
) -> AlignmentResult:
    """
    将 Whisper 的 segments 按顺序对齐到逐字稿句子。
    策略：按顺序消耗 Whisper 段，尽量让连续若干段对应一句逐字稿（文本最接近时截断）。
    无法匹配的逐字稿句跳过（不分配时间）。
    """
    out_sentences: list[AlignedSentence] = []
    skipped: list[int] = []
    w_idx = 0
    for i, stext in enumerate(transcript_sentences):
        stext_n = _normalize(stext)
        if not stext_n:
            skipped.append(i)
            out_sentences.append(AlignedSentence(0.0, 0.0, stext, aligned=False))
            continue

        best_start = best_end = None
        best_score = -1.0
        best_j = w_idx - 1
        acc_text = ""
        seg_start = None

        # 从当前 w_idx 开始，累加 Whisper 段，看何时与 stext 最接近
        for j in range(w_idx, len(whisper_segments)):
            seg = whisper_segments[j]
            acc_text += " " + (seg.get("text") or "")
            acc_text = acc_text.strip()
            if seg_start is None:
                seg_start = seg["start"]
            seg_end = seg["end"]

            acc_n = _normalize(acc_text)
            if not acc_n:
                continue

            # 简单相似度：较长句的包含关系或长度比
            if stext_n in acc_n or acc_n in stext_n:
                score = min(len(acc_n), len(stext_n)) / max(len(acc_n), len(stext_n), 1)
            else:
                score = min(len(acc_n), len(stext_n)) / max(len(acc_n), len(stext_n), 1) * 0.5

            if score > best_score:
                best_score = score
                best_start = seg_start
                best_end = seg_end
                best_j = j

            if len(acc_n) >= len(stext_n) * 0.8 and score >= 0.3:
                break

        if best_start is not None and best_end is not None and best_score >= 0.25:
            out_sentences.append(AlignedSentence(best_start, best_end, stext, aligned=True))
            w_idx = best_j + 1
        else:
            skipped.append(i)
            out_sentences.append(AlignedSentence(0.0, 0.0, stext, aligned=False))

    return AlignmentResult(
        sentences=out_sentences,
        skipped_indices=skipped,
        whisper_segments=whisper_segments,
    )


def _stage_log(msg: str) -> None:
    """写入 stderr 与进度文件，便于用户用 tail -f 看进度。"""
    try:
        from .progress_log import log_progress
        log_progress(f"[AutoCut] 阶段: {msg}")
    except Exception:
        print(f"[AutoCut] 阶段: {msg}", flush=True)


def run_sprint1_pipeline(
    md_path: str | Path,
    audio_path: str | Path,
    whisper_model: str = "base",
    output_json_path: str | Path | None = None,
) -> AlignmentResult:
    """
    Sprint 1 完整管线：读 MD → 读音频 → Whisper 转写 → 对齐 → 输出 JSON。
    """
    _stage_log("读取 Markdown 与音频…")
    content = read_md(md_path)
    sentences = md_to_plain_sentences(content)
    _stage_log("Whisper 转写中（约 2～5 分钟）…")
    whisper_segments = _whisper_transcribe(audio_path, model_size=whisper_model)
    _stage_log("Whisper 完成，对齐逐字稿…")
    result = align_whisper_to_transcript(whisper_segments, sentences)
    _stage_log("Sprint1 完成，已输出句子时间戳。")

    if output_json_path:
        Path(output_json_path).write_text(result.to_json(), encoding="utf-8")

    return result
