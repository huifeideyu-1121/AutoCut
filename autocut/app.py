"""
AutoCut Gradio UI：素材上传 → AI 分析 → EDL 时间线展示 → 预览/导出 → 保存加载项目。
V1：全片预览 720p、支持取消（通过中断）、简单错误处理；保存/加载项目为 EDL JSON。
"""
from __future__ import annotations

# 尽早输出，便于排查启动卡住（若卡在 import gradio 会在此之后无输出）
def _log(msg: str) -> None:
    import sys
    print(msg, file=sys.stderr, flush=True)

import atexit
import json
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

_log("AutoCut: 正在加载 Gradio...")
import gradio as gr

# run_analysis 同步执行时实时更新此状态，gr.Timer 每 3 秒读取并刷新前端 Status 框
_analysis_status: list[str] = [""]

# Stop 按钮置 True 后，run_analysis 的轮询循环与 pipeline 内会检查并退出
_cancel_requested: list[bool] = [False]

_temp_dirs: list[Path] = []


def _track_temp_dir(d: Path) -> None:
    _temp_dirs.append(d)


def _cleanup_temp_dirs() -> None:
    while _temp_dirs:
        d = _temp_dirs.pop(0)
        try:
            shutil.rmtree(d, ignore_errors=True)
        except Exception:
            pass


atexit.register(_cleanup_temp_dirs)


def _get_analysis_status() -> str:
    """供 gr.Timer 定时读取，用于刷新 Status 框显示当前步骤。"""
    return _analysis_status[0] if _analysis_status else ""


def _do_stop() -> str:
    """Stop 按钮：请求取消当前分析，由 run_analysis 轮询检测。"""
    _cancel_requested[0] = True
    return "已请求停止，请稍候…"

# 规避 Gradio 4.44 在 get_api_info 时对 bool schema 的 TypeError (gradio_client/utils.py get_type)
def _patch_gradio_client_bool_schema():
    try:
        import gradio_client.utils as utils
        if not getattr(utils, "_autocut_patched", False):
            _orig = getattr(utils, "get_type", None)
            if callable(_orig):
                def _get_type(schema):
                    if isinstance(schema, bool):
                        return "boolean"
                    return _orig(schema)
                utils.get_type = _get_type
                utils._autocut_patched = True
    except Exception:
        pass
_patch_gradio_client_bool_schema()


def _natural_sort_key(name: str) -> tuple:
    import re
    parts = re.split(r"(\d+)", name.lower())
    return tuple(int(p) if p.isdigit() else p for p in parts if p)


def _path(p) -> str | None:
    if p is None:
        return None
    if isinstance(p, (str, Path)):
        return str(p)
    return getattr(p, "name", None)


def _save_uploads_to_temp(md_file, audio_file, image_files) -> tuple[Path | None, Path | None, Path | None]:
    """将上传的文件保存到临时目录；图片按文件名自然排序。返回 (md_path, audio_path, image_folder)。逐字稿可选（图片驱动分段不需要）。"""
    md_p, audio_p = _path(md_file) if md_file else None, _path(audio_file)
    if not audio_p:
        return None, None, None
    tmp = Path(tempfile.mkdtemp(prefix="autocut_"))
    _track_temp_dir(tmp)
    md_path = None
    if md_p:
        md_path = tmp / "transcript.md"
        shutil.copy(md_p, md_path)
    audio_path = tmp / Path(audio_p).name
    shutil.copy(audio_p, audio_path)
    img_dir = tmp / "images"
    img_dir.mkdir()
    if image_files:
        if not isinstance(image_files, list):
            image_files = [image_files]
        for f in sorted(image_files, key=lambda x: _natural_sort_key(Path(_path(x) or "").name)):
            src = _path(f)
            if src:
                shutil.copy(src, img_dir / Path(src).name)
    return md_path, audio_path, img_dir if image_files else None


def _analysis_worker(audio_path, image_folder, result, cancel_check):
    """后台线程：图片驱动分段（Whisper 词级 + 图片文本对齐），无 LLM。cancel_check() 为 True 时退出。"""
    from .progress_log import log_progress
    try:
        if cancel_check and cancel_check():
            result["error"] = "已取消"
            result["edl"] = None
            result["done"] = True
            return
        _analysis_status[0] = "Whisper 词级转写（约 2～5 分钟）…"
        log_progress("[AutoCut] 阶段: Whisper 词级转写…")
        result["step"] = "whisper"
        result["pct"] = 0.3
        from .pipeline_s2 import run_image_driven_pipeline, PipelineCancelledError
        edl = run_image_driven_pipeline(
            audio_path, image_folder,
            output_edl_path=None,
            whisper_model="base",
            match_threshold=0.5,
            cancel_check=lambda: _cancel_requested[0],
        )
        for seg in edl.get("segments", []):
            for c in seg.get("clips", []):
                c["image_path"] = c.get("image", "")

        n_seg = len(edl.get("segments", []))
        report = edl.get("match_report") or {}
        msg = f"分析完成！{n_seg} 个片段（= 图片数），0 张未使用。"
        if report:
            msg += f" 匹配成功率 {report.get('success_rate_pct', '')}%，{report.get('need_confirm_count', 0)} 处需确认。"
            if report.get("order_warning"):
                msg += " " + report["order_warning"]
        _analysis_status[0] = msg
        log_progress("[AutoCut] 阶段: " + msg)
        result["edl"] = edl
        result["error"] = ""
        result["pct"] = 1.0
    except PipelineCancelledError:
        _analysis_status[0] = "任务已取消"
        log_progress("[AutoCut] 任务已取消")
        result["edl"] = None
        result["error"] = "已取消"
    except Exception as e:
        err = str(e) or "Unknown error"
        _analysis_status[0] = "分析出错: " + err
        log_progress("[AutoCut] 错误: " + err)
        result["edl"] = None
        result["error"] = err
    finally:
        result["done"] = True


def run_analysis(md_file, audio_file, image_files, api_key, match_strategy, match_threshold, exclusive_match, progress=gr.Progress()):
    """启动后台分析线程，主线程轮询进度并通过 gr.Progress 推送到前端。"""
    _dbg = "/tmp/autocut_debug.txt"
    try:
        with open(_dbg, "a") as _f:
            import datetime as _dt
            _f.write(f"[{_dt.datetime.now()}] run_analysis CALLED md={md_file!r} audio={audio_file!r} imgs={type(image_files).__name__}({len(image_files) if isinstance(image_files, list) else '?'})\n")
    except Exception:
        pass

    from .progress_log import log_progress, PROGRESS_FILE, _project_progress_file
    if not audio_file:
        try:
            with open(_dbg, "a") as _f:
                _f.write("  -> EARLY RETURN: missing audio\n")
        except Exception:
            pass
        return None, "请上传音频文件。"
    if not image_files:
        try:
            with open(_dbg, "a") as _f:
                _f.write("  -> EARLY RETURN: missing images\n")
        except Exception:
            pass
        return None, "请上传至少一张图片。"

    _cancel_requested[0] = False
    _cleanup_temp_dirs()
    _analysis_status[0] = "正在保存上传文件…"
    for p in (PROGRESS_FILE, _project_progress_file()):
        if p:
            try:
                p.write_text("", encoding="utf-8")
            except Exception:
                pass
    log_progress("[AutoCut] 阶段: 正在保存上传文件…")
    progress(0.05, desc="保存上传文件…")

    md_path, audio_path, image_folder = _save_uploads_to_temp(md_file, audio_file, image_files)
    if not audio_path or not image_folder:
        return None, "文件保存失败，请重新上传音频与图片。"

    result = {"edl": None, "error": "", "done": False, "step": "init", "pct": 0.1}
    t = threading.Thread(
        target=_analysis_worker,
        args=(audio_path, image_folder, result, lambda: _cancel_requested[0]),
        daemon=True,
    )
    t.start()
    log_progress("[AutoCut] 后台线程已启动")

    while not result["done"]:
        if _cancel_requested[0]:
            result["done"] = True
            result["error"] = "已取消"
            _analysis_status[0] = "任务已取消"
            return None, "任务已取消"
        time.sleep(1)
        pct = result.get("pct", 0.1)
        desc = _analysis_status[0] or "处理中…"
        try:
            progress(pct, desc=desc)
        except Exception:
            pass

    if result["error"]:
        return None, result["error"]
    progress(1.0, desc="分析完成")
    return result["edl"], ""


def build_edl_html(edl: dict | None, filter_need_confirm: bool = False) -> str:
    """将 EDL 渲染为简单 HTML 时间线表格；可选仅显示需确认（黄/红）片段。"""
    try:
        filter_need_confirm = bool(filter_need_confirm)
    except Exception:
        filter_need_confirm = False
    if not edl or not isinstance(edl, dict):
        return "<p>No EDL. Run analysis first.</p>"
    segs = edl.get("segments", [])
    report = edl.get("match_report") or {}
    rows = []
    for seg in segs:
        for c in seg.get("clips", []):
            status = seg.get("match_status") or c.get("match_status") or ""
            score = seg.get("match_score") if seg.get("match_score") is not None else c.get("match_score")
            anim = c.get("animation") or {}
            rows.append({
                "start": c.get("start_time", 0),
                "end": c.get("end_time", 0),
                "image": c.get("image", ""),
                "text": (seg.get("text", "") or c.get("text", ""))[:60],
                "effect": (c.get("ken_burns") or {}).get("type", ""),
                "trans": c.get("transition_in", ""),
                "status": status,
                "score": score,
                "image_type": c.get("image_type", ""),
                "overflow_message": anim.get("overflow_message", ""),
            })
    if filter_need_confirm:
        rows = [r for r in rows if r["status"] in ("yellow", "red")]
    if not rows:
        return "<p>No clips in EDL.</p>" if not filter_need_confirm else "<p>无黄/红片段，或尚未分析。</p>"
    # 顶部匹配报告
    html = ""
    if report:
        html += f"<p><strong>匹配成功率 {report.get('success_rate_pct', '')}%，{report.get('need_confirm_count', 0)} 处需要确认。</strong>"
        if report.get("order_warning"):
            html += f" <span style='color:#b45309'>{report['order_warning']}</span>"
        html += "</p>"
    # 状态列颜色：绿/黄/红
    def status_cell(s: str, score) -> str:
        if not s:
            return "<td></td>"
        color = "#15803d" if s == "green" else "#b45309" if s == "yellow" else "#b91c1c"
        label = "绿" if s == "green" else "黄" if s == "yellow" else "红"
        sc = f" {score}" if score is not None else ""
        return f"<td style='color:{color};font-weight:bold'>{label}{sc}</td>"
    html += '<table border="1" cellpadding="6"><tr><th>Start</th><th>End</th><th>Image</th><th>Text</th><th>状态</th><th>类型</th><th>动效</th><th>Effect</th><th>Transition</th></tr>'
    for r in rows:
        start = r.get("start", 0)
        end = r.get("end", 0)
        try:
            start_f = f"{float(start):.1f}"
            end_f = f"{float(end):.1f}"
        except (TypeError, ValueError):
            start_f, end_f = "0", "0"
        html += f"<tr><td>{start_f}s</td><td>{end_f}s</td><td>{r.get('image', '')}</td><td>{r.get('text', '')}</td>"
        html += status_cell(r.get("status"), r.get("score"))
        itype = r.get("image_type") or ""
        omsg = r.get("overflow_message") or ""
        if omsg and omsg != "无":
            omsg = f"<span style='color:#b45309' title='溢出'>{omsg}</span>"
        html += f"<td>{itype}</td><td>{omsg}</td><td>{r.get('effect', '')}</td><td>{r.get('trans', '')}</td></tr>"
    html += "</table>"
    return html


def _project_preview_path() -> Path:
    """预览视频固定保存到项目根目录，便于页面超时后仍能打开。"""
    return Path(__file__).resolve().parent.parent / "autocut_preview.mp4"


def do_preview(edl_json, md_file, audio_file, image_files, progress=gr.Progress()):
    """生成 720p 预览视频并返回路径。需要当前 EDL + 原始素材（用于临时目录）。"""
    if not edl_json:
        return None, "No EDL. Run analysis first."
    if not audio_file or not image_files:
        return None, "Re-upload audio and images for preview."
    try:
        progress(0.1, desc="Preparing...")
        md_path, audio_path, image_folder = _save_uploads_to_temp(md_file, audio_file, image_files)
        if not image_folder:
            return None, "Need images."
        tmp = image_folder.parent
        edl_path = tmp / "preview_edl.json"
        edl_path.write_text(json.dumps(edl_json, ensure_ascii=False, indent=2), encoding="utf-8")
        out_path = tmp / "preview_720p.mp4"
        from .render_edl import render_edl_to_mp4, PREVIEW_WIDTH, PREVIEW_HEIGHT

        def _preview_progress(current: int, total: int):
            p = 0.3 + 0.65 * (current / total) if total else 0.3
            progress(p, desc=f"Rendering 720p... {current}/{total} 片段")

        progress(0.3, desc="Rendering 720p...")
        render_edl_to_mp4(
            edl_path, audio_path, out_path,
            image_folder=image_folder, width=PREVIEW_WIDTH, height=PREVIEW_HEIGHT,
            progress_callback=_preview_progress,
        )
        progress(1.0, desc="Done.")
        # 复制到项目目录，避免临时目录清理或前端超时后找不到文件
        dest = _project_preview_path()
        shutil.copy2(out_path, dest)
        msg = f"预览已生成。若页面未显示视频，请直接打开: {dest}"
        return str(dest), msg
    except Exception as e:
        return None, str(e)


def do_export(edl_json, md_file, audio_file, image_files, out_name, progress=gr.Progress()):
    """导出 1080p MP4 到指定路径。"""
    if not edl_json:
        return None, "No EDL. Run analysis first."
    if not audio_file or not image_files:
        return None, "Re-upload audio and images for export."
    out_name = (out_name or "autocut_output.mp4").strip() or "autocut_output.mp4"
    if not out_name.endswith(".mp4"):
        out_name += ".mp4"
    try:
        progress(0.1, desc="Preparing...")
        md_path, audio_path, image_folder = _save_uploads_to_temp(md_file, audio_file, image_files)
        if not image_folder:
            return None, "Need images."
        tmp = image_folder.parent
        edl_path = tmp / "export_edl.json"
        edl_path.write_text(json.dumps(edl_json, ensure_ascii=False, indent=2), encoding="utf-8")
        out_path = Path(out_name).resolve()
        from .render_edl import render_edl_to_mp4
        from .render_ken_burns import WIDTH as EXPORT_W, HEIGHT as EXPORT_H

        def _export_progress(current: int, total: int):
            p = 0.3 + 0.65 * (current / total) if total else 0.3
            progress(p, desc=f"Rendering 1080p... {current}/{total} 片段")

        progress(0.3, desc="Rendering 1080p...")
        render_edl_to_mp4(
            edl_path, audio_path, out_path,
            image_folder=image_folder, width=EXPORT_W, height=EXPORT_H,
            progress_callback=_export_progress,
        )
        progress(1.0, desc="Done.")
        msg = f"导出已保存: {out_path}"
        return str(out_path), msg
    except Exception as e:
        return None, str(e)


def save_project(edl_json):
    """返回 EDL JSON 字符串供用户保存为文件。图片路径会被转为纯文件名，加载后配合重新上传即可正常使用。"""
    if not edl_json:
        return ""
    edl_copy = json.loads(json.dumps(edl_json))
    for seg in edl_copy.get("segments", []):
        for c in seg.get("clips", []):
            for key in ("image_path", "image"):
                val = c.get(key, "")
                if val:
                    c[key] = Path(val).name
            for layer in c.get("layers", []):
                f = layer.get("file", "")
                if f:
                    layer["file"] = Path(f).name
    return json.dumps(edl_copy, ensure_ascii=False, indent=2)


def load_project(file_obj):
    """从上传的 JSON 文件加载 EDL。"""
    path = _path(file_obj)
    if not path:
        return None, "Upload a project JSON file."
    try:
        raw = Path(path).read_text(encoding="utf-8")
        edl = json.loads(raw)
        return edl, "Project loaded. Re-upload audio and images to preview or export."
    except Exception as e:
        return None, str(e)


def create_app():
    with gr.Blocks(title="AutoCut", theme=gr.themes.Soft()) as app:
        app.queue(default_concurrency_limit=2)  # 允许 Stop 与分析同时被处理
        gr.Markdown("# AutoCut — 智能语义视频")
        edl_state = gr.State(None)

        with gr.Tabs():
            with gr.Tab("1. Upload & Analyze"):
                gr.Markdown("上传 **一条音频** 和 **多张图片**（按文件名顺序）。图片驱动分段：片段数 = 图片数，无需逐字稿与 API Key。")
                with gr.Row():
                    md_in = gr.File(label="Markdown（可选）", file_count="single", type="filepath")
                    audio_in = gr.File(label="Audio (.mp3/.wav/.m4a)", file_count="single", type="filepath")
                img_in = gr.File(label="Images (.png/.jpg/.webp)", file_count="multiple", type="filepath")
                api_key_in = gr.Textbox(label="OpenAI API Key (or set OPENAI_API_KEY)", type="password", placeholder="sk-...")
                with gr.Row():
                    match_strategy_in = gr.Dropdown(
                        label="匹配策略",
                        choices=["auto", "filename_first", "index_only", "clip"],
                        value="auto",
                        info="auto=按文件名检测；filename_first=文件名文本优先；index_only=序号兜底；clip=CLIP 语义",
                    )
                    match_threshold_in = gr.Slider(0.3, 0.8, value=0.5, step=0.1, label="匹配阈值 (0.3~0.8)")
                    exclusive_in = gr.Radio(
                        label="匹配方式",
                        choices=["独占（每张图只用一次）", "贪心（可重复使用）"],
                        value="独占（每张图只用一次）",
                    )
                with gr.Row():
                    run_btn = gr.Button("Run Analysis", variant="primary")
                    stop_btn = gr.Button("Stop", variant="stop")
                from .progress_log import PROGRESS_FILE as _progress_path, _project_progress_file
                _proj_path = _project_progress_file()
                if _proj_path and _proj_path != _progress_path:
                    _tail_txt = "```\ntail -f \"%s\"\n```\n或\n```\ntail -f \"%s\"\n```" % (_progress_path, _proj_path)
                else:
                    _tail_txt = "```\ntail -f \"%s\"\n```" % _progress_path
                gr.Markdown(
                    "**看实时进度（推荐）**：若上方 Status 不刷新，请新开终端执行：\n\n%s\n\n"
                    "分析运行时会持续追加步骤（图片驱动：Whisper 词级转写 → 文本对齐 → 完成）。"
                    " 若 /tmp 无更新，请用项目目录下的路径。" % _tail_txt
                )
                status_out = gr.Textbox(label="Status", interactive=False, placeholder="点击 Run Analysis 后这里会显示当前步骤（或请看终端）…")
                err_out = gr.Textbox(label="Error", interactive=False, visible=True)
                status_timer = gr.Timer(value=2, active=True)
                status_timer.tick(fn=_get_analysis_status, outputs=[status_out], concurrency_limit=None)
                stop_click = stop_btn.click(fn=_do_stop, outputs=[status_out])
                run_btn.click(
                    fn=run_analysis,
                    inputs=[md_in, audio_in, img_in, api_key_in, match_strategy_in, match_threshold_in, exclusive_in],
                    outputs=[edl_state, err_out],
                    cancels=[stop_click],
                )

            with gr.Tab("2. EDL Timeline"):
                gr.Markdown("Segment and clip list. Run analysis first. 时间线顶部显示匹配成功率与需确认数。")
                filter_confirm_cb = gr.Checkbox(label="仅显示需确认（黄/红）片段", value=False)
                edl_html = gr.HTML(value="<p>No EDL. Run analysis first.</p>")

                def _build_edl_html(edl, filter_need_confirm):
                    return build_edl_html(edl, filter_need_confirm=bool(filter_need_confirm))

                edl_state.change(fn=_build_edl_html, inputs=[edl_state, filter_confirm_cb], outputs=[edl_html])
                filter_confirm_cb.change(fn=_build_edl_html, inputs=[edl_state, filter_confirm_cb], outputs=[edl_html])

            with gr.Tab("3. Preview & Export"):
                gr.Markdown("**Preview**: 720p. **Export**: 1080p MP4. Use same uploads as in step 1 (or re-upload after load).")
                with gr.Row():
                    preview_btn = gr.Button("Generate Preview (720p)")
                    export_btn = gr.Button("Export MP4 (1080p)", variant="primary")
                out_name = gr.Textbox(label="Export path (filename or path)", value="autocut_output.mp4")
                video_out = gr.Video(label="Preview")
                preview_status = gr.Textbox(label="Preview / Export status", interactive=False)
                preview_btn.click(
                    fn=do_preview,
                    inputs=[edl_state, md_in, audio_in, img_in],
                    outputs=[video_out, preview_status],
                )
                export_btn.click(
                    fn=do_export,
                    inputs=[edl_state, md_in, audio_in, img_in, out_name],
                    outputs=[video_out, preview_status],
                )

            with gr.Tab("4. Save / Load Project"):
                gr.Markdown("Save: copy the JSON below to a file. Load: upload that file to restore EDL.")
                save_btn = gr.Button("Copy EDL JSON to clipboard / show below")
                saved_json = gr.Code(label="Project (EDL) JSON", language="json", lines=20)
                save_btn.click(fn=save_project, inputs=[edl_state], outputs=[saved_json])
                load_file = gr.File(label="Load project JSON", file_count="single", type="filepath")
                load_btn = gr.Button("Load Project")
                load_status = gr.Textbox(label="Load status", interactive=False)
                load_btn.click(fn=load_project, inputs=[load_file], outputs=[edl_state, load_status])

        return app


def launch(share: bool = False, server_port: int | None = None):
    import sys
    try:
        _log("AutoCut: 正在创建界面...")
        app = create_app()
        _log("AutoCut: 正在启动服务器...")
        from .progress_log import PROGRESS_FILE, _project_progress_file, ensure_progress_file
        ensure_progress_file()
        proj = _project_progress_file()
        _log("后端进度将写入: %s 与 %s" % (PROGRESS_FILE, proj if proj else "（无）"))
        _log("新开终端执行: tail -f \"%s\" 或 tail -f \"%s\"" % (PROGRESS_FILE, proj or PROGRESS_FILE))
    except Exception as e:
        print("create_app() failed:", e, file=sys.stderr)
        raise

    # --- Gradio 4.44 macOS 兼容修复 ---
    # 问题链：server_name="0.0.0.0" → local_url="http://localhost:PORT/"
    #   1) networking.url_ok(local_url) 失败 → ValueError（多次 launch 破坏队列）
    #   2) httpx.get(local_url+"startup-events", timeout=None) 挂死 → 队列 worker 永远不启动
    # 修复：patch url_ok + 后台线程用 127.0.0.1 触发 startup-events
    try:
        import gradio.networking as _gnet
        _gnet.url_ok = lambda url: True
    except Exception:
        pass

    port = server_port if server_port is not None else 7860

    def _trigger_startup(p: int):
        """后台线程：等服务器就绪后用 127.0.0.1 触发 startup-events，启动队列 worker。"""
        import httpx
        url = f"http://127.0.0.1:{p}/startup-events"
        for i in range(30):
            time.sleep(1)
            try:
                r = httpx.get(url, timeout=5)
                if r.status_code == 200:
                    _log(f"startup-events 已触发 (127.0.0.1:{p})")
                    return
            except Exception:
                pass
        _log("WARNING: 无法触发 startup-events，队列可能不工作")

    for attempt in range(10):
        try:
            _log(f"尝试在 0.0.0.0:{port} 启动...")
            t = threading.Thread(target=_trigger_startup, args=(port,), daemon=True)
            t.start()
            app.launch(
                share=share, server_port=port, show_error=True,
                server_name="0.0.0.0", show_api=False,
            )
            _log(f"AutoCut 已启动: http://127.0.0.1:{port}")
            return app
        except OSError as e:
            if "port" in str(e).lower():
                port += 1
                _log(f"端口被占用，尝试 {port}...")
                continue
            raise
    _log("多次尝试均失败，请手动指定端口: python run_app.py --port 8765")
    return app


if __name__ == "__main__":
    import argparse
    _log("AutoCut: 正在启动...")
    p = argparse.ArgumentParser()
    p.add_argument("--share", action="store_true")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    _log(f"AutoCut: 将在端口 {a.port} 启动，请稍候（首次加载可能较慢）...")
    launch(share=a.share, server_port=a.port)
