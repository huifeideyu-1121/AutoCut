"""
批量生成调度：文件夹扫描/校验 → 串行分析（Whisper + EDL） → 并行渲染 → 报告。
"""
from __future__ import annotations

import json
import multiprocessing
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}


def _log(msg: str) -> None:
    try:
        from .progress_log import log_progress
        log_progress(f"[Batch] {msg}")
    except Exception:
        print(f"[Batch] {msg}", flush=True)


def _find_first(directory: Path, extensions: set[str]) -> Path | None:
    """在目录中按文件名排序找到第一个匹配扩展名的文件。"""
    candidates = sorted(
        [f for f in directory.iterdir() if f.is_file() and f.suffix.lower() in extensions],
        key=lambda p: p.name.lower(),
    )
    return candidates[0] if candidates else None


def scan_and_validate(input_dir: str | Path) -> list[dict]:
    """
    扫描 input_dir 下的子文件夹，校验每个项目的素材完整性。
    返回列表，每项: {"name", "path", "status": "valid"|"skipped", "reason", "md_file", "audio_file", "image_dir"}
    """
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise ValueError(f"输入文件夹不存在: {input_dir}")

    subdirs = sorted(
        [d for d in input_dir.iterdir() if d.is_dir()],
        key=lambda p: p.name.lower(),
    )
    if not subdirs:
        raise ValueError(f"输入文件夹为空（无子文件夹）: {input_dir}")

    projects: list[dict] = []
    for d in subdirs:
        project: dict[str, Any] = {"name": d.name, "path": str(d), "status": "valid", "reason": ""}

        md_file = _find_first(d, {".md"})
        audio_file = _find_first(d, AUDIO_EXTENSIONS)
        image_dir = d / "images"

        if not audio_file:
            project["status"] = "skipped"
            project["reason"] = "缺少音频文件"
        elif not image_dir.is_dir():
            project["status"] = "skipped"
            project["reason"] = "缺少 images/ 文件夹"
        else:
            image_count = sum(1 for f in image_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)
            if image_count == 0:
                project["status"] = "skipped"
                project["reason"] = "images/ 文件夹中无图片"

        project["md_file"] = str(md_file) if md_file else None
        project["audio_file"] = str(audio_file) if audio_file else None
        project["image_dir"] = str(image_dir) if image_dir.is_dir() else None

        projects.append(project)

    return projects


def batch_generate(
    projects: list[dict],
    settings: dict,
    status_dict: dict,
    cancel_flag: list[bool],
) -> list[dict]:
    """
    批量生成主函数。
    settings keys: resolution, fps, animation_style ("auto"|"off"), parallel_count, output_dir
    status_dict: 主线程可读的共享状态，key=项目名, value={"status", "progress", "elapsed", ...}
    cancel_flag: [False]，置 True 时停止排入新任务。
    返回每个项目的结果列表。
    """
    from .pipeline_s2 import run_image_driven_pipeline, PipelineCancelledError

    output_dir = Path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    valid_projects = [p for p in projects if p["status"] == "valid"]
    enable_animation = settings.get("animation_style", "auto") == "auto"
    resolution = settings.get("resolution", "1080p")
    fps = int(settings.get("fps", 30))
    parallel_count = max(1, int(settings.get("parallel_count", os.cpu_count() // 2 or 2)))

    results: list[dict] = []
    edl_infos: list[dict] = []

    # ------ Phase 1: 串行分析 ------
    _log(f"Phase 1 开始：串行分析 {len(valid_projects)} 个项目")
    status_dict["_phase"] = "分析"
    status_dict["_total"] = len(valid_projects)
    status_dict["_completed"] = 0

    for idx, proj in enumerate(valid_projects):
        if cancel_flag[0]:
            _log("用户取消，停止分析。")
            break

        name = proj["name"]
        status_dict[name] = {"status": "分析中", "progress": 0, "phase": "analysis"}
        _log(f"分析 [{idx + 1}/{len(valid_projects)}]: {name}")
        t0 = time.time()

        # 断点续传：如果输出已存在则跳过
        output_mp4 = output_dir / f"{name}.mp4"
        if output_mp4.exists():
            _log(f"输出已存在，跳过: {output_mp4}")
            status_dict[name] = {"status": "已跳过（已存在）", "progress": 1.0, "phase": "done"}
            results.append({
                "name": name, "status": "skipped_existing",
                "output": str(output_mp4), "reason": "输出文件已存在",
            })
            status_dict["_completed"] = status_dict.get("_completed", 0) + 1
            continue

        try:
            edl = run_image_driven_pipeline(
                audio_path=proj["audio_file"],
                image_folder=proj["image_dir"],
                whisper_model="base",
                match_threshold=0.5,
                enable_animation=enable_animation,
            )
            elapsed = round(time.time() - t0, 1)
            status_dict[name] = {"status": "分析完成", "progress": 1.0, "phase": "analyzed", "elapsed": elapsed}

            # 保存 EDL 到输出目录（供渲染使用 + 用户查看调试）
            edl_out_path = output_dir / f"{name}_edl.json"
            edl_out_path.parent.mkdir(parents=True, exist_ok=True)
            edl_out_path.write_text(json.dumps(edl, ensure_ascii=False, indent=2), encoding="utf-8")

            edl_infos.append({
                "name": name,
                "edl_path": str(edl_out_path),
                "audio_file": proj["audio_file"],
                "image_dir": proj["image_dir"],
                "output_mp4": str(output_mp4),
                "match_report": edl.get("match_report", {}),
            })
        except PipelineCancelledError:
            status_dict[name] = {"status": "已取消", "progress": 0, "phase": "cancelled"}
            results.append({"name": name, "status": "cancelled", "reason": "用户取消"})
        except Exception as e:
            elapsed = round(time.time() - t0, 1)
            err_msg = str(e) or "Unknown error"
            _log(f"分析失败 [{name}]: {err_msg}")
            status_dict[name] = {"status": f"分析失败: {err_msg[:80]}", "progress": 0, "phase": "failed"}
            results.append({"name": name, "status": "failed", "reason": err_msg, "duration": f"{elapsed:.0f}s"})

        status_dict["_completed"] = status_dict.get("_completed", 0) + 1

    if cancel_flag[0] or not edl_infos:
        _log("Phase 1 结束，无需渲染。")
        status_dict["_phase"] = "完成"
        _add_skipped_projects(projects, results)
        return results

    # ------ Phase 2: 并行渲染 ------
    _log(f"Phase 2 开始：并行渲染 {len(edl_infos)} 个项目 (并行数={parallel_count})")
    status_dict["_phase"] = "渲染"
    status_dict["_completed"] = 0
    status_dict["_total"] = len(edl_infos)

    for info in edl_infos:
        status_dict[info["name"]] = {"status": "排队中", "progress": 0, "phase": "render_queued"}

    ctx = multiprocessing.get_context("spawn")
    # spawn 下不能把普通 multiprocessing.Queue 通过 starmap 传给 Pool 子进程，会报
    # "Queue objects should only be shared between inheritance"。Manager().Queue() 为可 pickle 的代理，可安全传递。
    manager = ctx.Manager()
    progress_queue = manager.Queue()

    # daemon 线程：从 Queue 读取子进程进度并更新 status_dict
    queue_stop = threading.Event()

    def _drain_queue():
        while not queue_stop.is_set():
            try:
                while True:
                    msg = progress_queue.get_nowait()
                    pname = msg.get("project", "")
                    if pname and pname in status_dict:
                        status_dict[pname].update({
                            k: v for k, v in msg.items() if k != "project"
                        })
            except Exception:
                pass
            time.sleep(0.5)

    drain_thread = threading.Thread(target=_drain_queue, daemon=True)
    drain_thread.start()

    from .batch_worker import render_worker

    render_args = [
        (
            info["name"],
            info["edl_path"],
            info["audio_file"],
            info["output_mp4"],
            info["image_dir"],
            {"resolution": resolution, "fps": fps},
            progress_queue,
        )
        for info in edl_infos
        if not cancel_flag[0]
    ]

    render_results: list[dict] = []
    try:
        with ctx.Pool(processes=min(parallel_count, len(render_args))) as pool:
            render_results = pool.starmap(render_worker, render_args)
    except Exception as e:
        _log(f"并行渲染池异常: {e}")
    finally:
        queue_stop.set()
        drain_thread.join(timeout=2)
        try:
            while True:
                msg = progress_queue.get_nowait()
                pname = msg.get("project", "")
                if pname and pname in status_dict:
                    status_dict[pname].update({k: v for k, v in msg.items() if k != "project"})
        except Exception:
            pass
        try:
            manager.shutdown()
        except Exception:
            pass

    for rr in render_results:
        name = rr.get("name", "")
        if rr.get("status") == "success":
            status_dict[name] = {"status": "完成", "progress": 1.0, "phase": "done",
                                 "elapsed": rr.get("duration", "")}
        else:
            status_dict[name] = {"status": f"渲染失败: {rr.get('reason', '')[:80]}", "progress": 0, "phase": "failed"}
        status_dict["_completed"] = status_dict.get("_completed", 0) + 1

    results.extend(render_results)

    # 合并 match_report 到 results
    match_lookup = {info["name"]: info.get("match_report", {}) for info in edl_infos}
    for r in results:
        mr = match_lookup.get(r["name"])
        if mr:
            rate_pct = mr.get("success_rate_pct", 100)
            r["match_rate"] = round(rate_pct / 100, 2)

    # EDL 文件保留在输出目录，不再删除

    _add_skipped_projects(projects, results)
    status_dict["_phase"] = "完成"
    _log("批量生成全部完成。")
    return results


def _add_skipped_projects(projects: list[dict], results: list[dict]) -> None:
    """把校验阶段跳过的项目加到 results 里。"""
    existing_names = {r["name"] for r in results}
    for p in projects:
        if p["name"] not in existing_names and p["status"] == "skipped":
            results.append({"name": p["name"], "status": "skipped", "reason": p.get("reason", "")})


def generate_report(
    projects: list[dict],
    results: list[dict],
    output_dir: str | Path,
    total_start_time: float,
) -> dict:
    """生成 batch_report.json 并写入 output_dir。"""
    output_dir = Path(output_dir)
    total_elapsed = time.time() - total_start_time
    mins, secs = divmod(int(total_elapsed), 60)

    succeeded = sum(1 for r in results if r.get("status") == "success")
    failed = sum(1 for r in results if r.get("status") == "failed")
    skipped = sum(1 for r in results if r.get("status") in ("skipped", "skipped_existing"))
    cancelled = sum(1 for r in results if r.get("status") == "cancelled")

    report = {
        "total": len(projects),
        "processed": succeeded + failed,
        "skipped": skipped,
        "succeeded": succeeded,
        "failed": failed,
        "cancelled": cancelled,
        "total_duration": f"{mins:02d}:{secs:02d}",
        "projects": [],
    }

    for r in results:
        entry: dict[str, Any] = {"name": r["name"], "status": r["status"]}
        if r.get("output"):
            entry["output"] = r["output"]
        if r.get("duration"):
            entry["duration"] = r["duration"]
        if r.get("reason"):
            entry["reason"] = r["reason"]
        if r.get("match_rate") is not None:
            entry["match_rate"] = r["match_rate"]
        if r.get("video_length"):
            entry["video_length"] = r["video_length"]
        if r.get("segments"):
            entry["segments"] = r["segments"]
        report["projects"].append(entry)

    report_path = output_dir / "batch_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _log(f"报告已生成: {report_path}")
    return report
