"""
批量渲染 Worker：顶层函数，供 multiprocessing.Pool 在子进程中调用。
必须为模块顶层函数（可 pickle），不可用 lambda/闭包/嵌套函数。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


def _safe_queue_put(q: Any, item: dict) -> None:
    try:
        q.put(item)
    except (BrokenPipeError, OSError):
        pass


def render_worker(
    project_name: str,
    edl_path: str,
    audio_path: str,
    output_path: str,
    image_folder: str,
    settings: dict,
    progress_queue: Any,
) -> dict:
    """
    渲染单个项目的视频。由 batch_runner 通过 Pool.starmap 调用。
    settings keys: resolution, fps
    progress_queue: multiprocessing.Manager().Queue()，用于回传进度。
    返回 {"name", "status", "output"|"reason", "duration", ...}
    """
    t0 = time.time()
    try:
        _safe_queue_put(progress_queue, {"project": project_name, "status": "渲染中", "progress": 0, "phase": "rendering"})

        from autocut.render_edl import render_edl_to_mp4

        resolution = settings.get("resolution", "1080p")
        fps = int(settings.get("fps", 30))

        # 根据 resolution 预设获取宽高
        from autocut.render_edl import RESOLUTION_PRESETS, WIDTH, HEIGHT
        w, h = RESOLUTION_PRESETS.get(resolution, (WIDTH, HEIGHT))

        def _progress_cb(current: int, total: int):
            pct = round(current / total, 2) if total > 0 else 0
            _safe_queue_put(progress_queue, {
                "project": project_name,
                "status": f"渲染中 {current}/{total}",
                "progress": pct,
                "phase": "rendering",
            })

        render_edl_to_mp4(
            edl_path=edl_path,
            audio_path=audio_path,
            output_mp4_path=output_path,
            image_folder=image_folder,
            fps=fps,
            width=w,
            height=h,
            progress_callback=_progress_cb,
        )

        elapsed = round(time.time() - t0, 1)
        mins, secs = divmod(int(elapsed), 60)
        duration_str = f"{mins:02d}:{secs:02d}"

        # 读取 EDL 获取 segments 数和视频时长
        segments_count = 0
        video_length = ""
        try:
            edl = json.loads(Path(edl_path).read_text(encoding="utf-8"))
            segments_count = sum(len(seg.get("clips", [])) for seg in edl.get("segments", []))
            all_clips = [c for seg in edl.get("segments", []) for c in seg.get("clips", [])]
            if all_clips:
                max_end = max(c.get("end_time", 0) for c in all_clips)
                vm, vs = divmod(int(max_end), 60)
                video_length = f"{vm:02d}:{vs:02d}"
        except Exception:
            pass

        _safe_queue_put(progress_queue, {"project": project_name, "status": "完成", "progress": 1.0, "phase": "done"})
        return {
            "name": project_name,
            "status": "success",
            "output": output_path,
            "duration": duration_str,
            "video_length": video_length,
            "segments": segments_count,
        }

    except Exception as e:
        elapsed = round(time.time() - t0, 1)
        mins, secs = divmod(int(elapsed), 60)
        err_msg = str(e) or "Unknown error"
        _safe_queue_put(progress_queue, {"project": project_name, "status": f"失败: {err_msg[:80]}", "progress": 0, "phase": "failed"})
        return {
            "name": project_name,
            "status": "failed",
            "reason": err_msg,
            "duration": f"{mins:02d}:{secs:02d}",
        }
