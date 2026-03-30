"""
Sprint 2 管线：句子时间戳 + 图片文件夹 → LLM 分段 → 图文匹配（文件名优先 / 序号兜底 / CLIP 可选）→ EDL。
另提供图片驱动管线：音频 + 图片文件夹 → Whisper 词级 → 图片文本对齐 → EDL（片段数 = 图片数）。
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Callable


def _stage_log(msg: str) -> None:
    """写入 stderr 与进度文件，便于用户用 tail -f 看进度。"""
    try:
        from .progress_log import log_progress
        log_progress(f"[AutoCut] 阶段: {msg}")
    except Exception:
        print(f"[AutoCut] 阶段: {msg}", flush=True)

from .llm_segment import segment_sentences
from .images import scan_image_folder
from .filename_match import (
    assign_by_filename_text,
    detect_naming_mode,
    SegmentMatchInfo,
)
from .clip_match import assign_images_to_segments, subduration_by_semantic, _load_clip
from .edl_build import build_edl
from .edl_animation import enrich_edl_with_animation
from .audio import load_audio_meta
from .image_driven_align import parse_image_folder, align_image_texts_to_whisper
from .whisper_align import transcribe_audio_to_words


def _match_infos_to_dicts(match_infos: list[SegmentMatchInfo]) -> list[dict]:
    """转为 build_edl 需要的 match_infos 列表。"""
    return [
        {
            "match_method": m.match_method,
            "match_score": m.match_score,
            "match_status": m.match_status,
            "image_index": m.image_index,
        }
        for m in match_infos
    ]


def run_sprint2_pipeline(
    sentences_json_path: str | Path,
    image_folder: str | Path,
    output_edl_path: str | Path | None = None,
    openai_api_key: str | None = None,
    match_strategy: str = "auto",
    filename_match_threshold: float = 0.5,
    segment_granularity: str = "standard",
    exclusive_match: bool = True,
) -> dict:
    """
    输入：Sprint 1 输出的句子 JSON、图片文件夹。
    输出：完整 EDL dict（并可选写入 output_edl_path）。
    match_strategy: "auto"（按前 5 张检测命名模式选文件名或 CLIP）| "filename_first" | "index_only" | "clip"
    filename_match_threshold: 文件名文本匹配阈值，默认 0.5，用户可微调 0.3~0.8。
    segment_granularity: "fine"（每句一段）| "standard"（LLM 语义）| "coarse"（粗放合并）。
    exclusive_match: True=独占（每张图只用一次），False=贪心（每张图可重复使用）。
    """
    _stage_log("LLM 分段 + 图文匹配…")
    if openai_api_key:
        import os
        os.environ["OPENAI_API_KEY"] = openai_api_key

    path = Path(sentences_json_path)
    raw = path.read_text(encoding="utf-8")
    sentences = json.loads(raw)
    if not sentences or not all(s.get("start_time") is not None for s in sentences):
        raise ValueError("Invalid sentences JSON: need start_time, end_time, text per item")

    _stage_log("LLM 分段中…")
    segments_list = segment_sentences(sentences, granularity=segment_granularity.strip().lower() or "standard")
    segments = [
        {"start_time": s.start_time, "end_time": s.end_time, "text": s.text}
        for s in segments_list
    ]
    segment_texts = [s.text for s in segments_list]

    _stage_log("扫描图片文件夹…")
    image_paths = scan_image_folder(image_folder)
    if not image_paths:
        raise ValueError("No images in image folder")

    _stage_log("图文匹配中…")
    strategy = match_strategy.strip().lower()
    if strategy == "auto":
        strategy = "filename_first" if detect_naming_mode(image_paths) == "filename_text" else "clip"

    assignments: list[list[int]]
    match_infos: list[dict] = []

    order_warning: str | None = None
    if strategy == "filename_first" or strategy == "index_only":
        # 文件名文本匹配 + 序号兜底（index_only 时 threshold 可设很高以强制走兜底）
        th = filename_match_threshold if strategy == "filename_first" else 1.0
        asgn, infos, _, order_warning = assign_by_filename_text(
            segments, image_paths,
            threshold=th, text_source=segment_texts, exclusive=exclusive_match,
        )
        assignments = asgn
        match_infos = _match_infos_to_dicts(infos)
    else:
        # clip：CLIP 语义匹配
        model, processor = _load_clip()
        assignments, _ = assign_images_to_segments(
            segments, image_paths, model=model, processor=processor
        )
        for seg_idx in range(len(segments)):
            inds = assignments[seg_idx] if seg_idx < len(assignments) else []
            if inds:
                match_infos.append({
                    "match_method": "clip_semantic",
                    "match_score": None,
                    "match_status": "green",
                    "image_index": None,
                })
            else:
                match_infos.append({
                    "match_method": "clip_semantic",
                    "match_score": None,
                    "match_status": "red",
                    "image_index": None,
                })

    # 构建 clip_timings
    clip_timings: list[list[tuple[int, float, float]]] = []
    if strategy == "clip":
        model, processor = _load_clip()
        for seg_idx, seg in enumerate(segments):
            inds = assignments[seg_idx] if seg_idx < len(assignments) else []
            if not inds:
                clip_timings.append([])
                continue
            timings = subduration_by_semantic(
                seg.get("text", ""),
                inds,
                image_paths,
                seg["start_time"],
                seg["end_time"],
                model,
                processor,
            )
            clip_timings.append(timings)
    else:
        # 文件名/序号匹配：每段一图，整段时长一个 clip
        for seg_idx, seg in enumerate(segments):
            inds = assignments[seg_idx] if seg_idx < len(assignments) else []
            if not inds:
                clip_timings.append([])
                continue
            st, et = seg["start_time"], seg["end_time"]
            clip_timings.append([(inds[0], st, et)])

    # 匹配质量报告：成功率、需确认数、乱序警告（PRD 2.3.3）
    match_report: dict = {}
    if match_infos:
        green_count = sum(1 for m in match_infos if m.get("match_status") == "green")
        need_confirm = sum(1 for m in match_infos if m.get("match_status") in ("yellow", "red"))
        total = len(match_infos)
        match_report = {
            "success_rate_pct": round(100 * green_count / total, 1) if total else 0,
            "need_confirm_count": need_confirm,
            "order_warning": order_warning,
        }

    _stage_log("构建 EDL…")
    edl = build_edl(
        segments=segments,
        assignments=assignments,
        clip_timings=clip_timings,
        image_paths=image_paths,
        segment_texts=segment_texts or [s.get("text", "") for s in segments],
        match_infos=match_infos if match_infos else None,
        match_report=match_report or None,
    )
    _stage_log("动效扩展…")
    layers_base_dir = tempfile.mkdtemp(prefix="autocut_layers_")
    edl = enrich_edl_with_animation(
        edl, image_folder=image_folder, run_separation=True, layers_base_dir=layers_base_dir
    )
    edl["_layers_temp_dir"] = layers_base_dir
    _stage_log("Sprint2 完成，EDL 已就绪。")

    if output_edl_path:
        Path(output_edl_path).write_text(
            json.dumps(edl, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return edl


class PipelineCancelledError(Exception):
    """用户点击 Stop 取消任务时抛出。"""
    pass


def run_image_driven_pipeline(
    audio_path: str | Path,
    image_folder: str | Path,
    output_edl_path: str | Path | None = None,
    whisper_model: str = "base",
    match_threshold: float = 0.5,
    cancel_check: Callable[[], bool] | None = None,
    sync_offset_seconds: float = 0.0,
    enable_animation: bool = True,
) -> dict:
    """
    图片驱动管线：音频 + 图片文件夹 → Whisper 词级转写 → 图片文件名文本对齐 → EDL。
    片段数 = 图片数，无 LLM 调用，无外部 API 依赖。
    cancel_check: 可选，返回 True 时抛出 PipelineCancelledError 中止。
    enable_animation: False 时跳过区域检测与动效扩展，图片静态展示。
    """
    if cancel_check and cancel_check():
        raise PipelineCancelledError("已取消")
    _stage_log("图片驱动分段：Whisper 词级转写…")
    words = transcribe_audio_to_words(audio_path, model_size=whisper_model)
    if cancel_check and cancel_check():
        raise PipelineCancelledError("已取消")

    # 优先用音频文件真实时长（与画面匹配的根本），多级回退并写入调试文件便于验证
    duration_source = "whisper"
    audio_duration = words[-1]["end"] if words else 0.0
    try:
        audio_duration = load_audio_meta(audio_path).duration_seconds
        duration_source = "pydub"
    except Exception:
        try:
            from moviepy import AudioFileClip
            audio_duration = float(AudioFileClip(str(audio_path)).duration)
            duration_source = "moviepy"
        except Exception:
            try:
                import subprocess
                out = subprocess.run(
                    ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if out.returncode == 0 and out.stdout.strip():
                    audio_duration = float(out.stdout.strip())
                    duration_source = "ffprobe"
            except Exception:
                pass

    _stage_log(f"音画同步: duration_source={duration_source}, duration_seconds={audio_duration:.3f}")

    _stage_log("解析图片文件名…")
    image_items = parse_image_folder(image_folder)
    if not image_items:
        raise ValueError("No images in image folder")
    if cancel_check and cancel_check():
        raise PipelineCancelledError("已取消")

    _stage_log("文本-时间戳对齐（含静音检测精修）…")
    aligned = align_image_texts_to_whisper(
        words,
        image_items,
        match_threshold=match_threshold,
        audio_duration=audio_duration,
        audio_path=audio_path,
    )
    if sync_offset_seconds != 0:
        for s in aligned:
            s["start_time"] = round(max(0, s["start_time"] + sync_offset_seconds), 2)
            s["end_time"] = round(max(0, s["end_time"] + sync_offset_seconds), 2)
        _stage_log(f"音画同步: 已应用偏移 sync_offset={sync_offset_seconds:+.2f}s")

    segments = [
        {"start_time": s["start_time"], "end_time": s["end_time"], "text": s.get("text", "")}
        for s in aligned
    ]
    image_paths = [Path(s["image_path"]) for s in aligned]
    assignments = [[i] for i in range(len(aligned))]
    clip_timings = [
        [(i, aligned[i]["start_time"], aligned[i]["end_time"])]
        for i in range(len(aligned))
    ]
    match_infos = [
        {
            "match_method": s.get("match_method", "image_driven"),
            "match_score": s.get("match_score"),
            "match_status": s.get("match_status"),
            "image_index": s.get("image_index"),
        }
        for s in aligned
    ]
    green_count = sum(1 for m in match_infos if m.get("match_status") == "green")
    need_confirm = sum(1 for m in match_infos if m.get("match_status") in ("yellow", "red"))
    match_report = {
        "success_rate_pct": round(100 * green_count / len(match_infos), 1) if match_infos else 0,
        "need_confirm_count": need_confirm,
        "order_warning": None,
    }

    _stage_log("构建 EDL…")
    edl = build_edl(
        segments=segments,
        assignments=assignments,
        clip_timings=clip_timings,
        image_paths=image_paths,
        segment_texts=[s.get("text", "") for s in aligned],
        match_infos=match_infos,
        match_report=match_report,
    )
    edl["unused_image_count"] = 0  # 图片驱动下全部使用

    if cancel_check and cancel_check():
        raise PipelineCancelledError("已取消")
    if enable_animation:
        _stage_log("动效扩展…")
        layers_base_dir = tempfile.mkdtemp(prefix="autocut_layers_")
        edl = enrich_edl_with_animation(
            edl, image_folder=image_folder, run_separation=True, layers_base_dir=layers_base_dir
        )
        edl["_layers_temp_dir"] = layers_base_dir
    else:
        _stage_log("动效已关闭，跳过区域检测。")
    _stage_log("图片驱动管线完成，EDL 已就绪。")

    if output_edl_path:
        Path(output_edl_path).write_text(
            json.dumps(edl, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return edl
