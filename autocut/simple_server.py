"""
AutoCut 简易网页版：单页上传 md/音频/图片，一键生成 MP4。
不依赖 Gradio，无 localhost 检测，绑定 0.0.0.0 即可用。
"""
from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path

try:
    from fastapi import FastAPI, File, Form, UploadFile
    from fastapi.responses import HTMLResponse, FileResponse
    from fastapi.staticfiles import StaticFiles
except ImportError:
    raise SystemExit("请安装: pip install fastapi uvicorn python-multipart")

import uvicorn

app = FastAPI(title="AutoCut")


def _parse_threshold(s: str | None) -> float:
    """解析匹配阈值，保证在 0.3~0.8。"""
    if s is None or s == "":
        return 0.5
    try:
        return max(0.3, min(0.8, float(s)))
    except (TypeError, ValueError):
        return 0.5


def _natural_sort_key(name: str) -> tuple:
    parts = re.split(r"(\d+)", name.lower())
    return tuple(int(p) if p.isdigit() else p for p in parts if p)


def _save_uploads(md_file: UploadFile, audio_file: UploadFile, image_files: list[UploadFile]) -> tuple[Path, Path, Path]:
    """保存上传到临时目录，返回 (md_path, audio_path, images_dir)。"""
    tmp = Path(tempfile.mkdtemp(prefix="autocut_web_"))
    md_path = tmp / "transcript.md"
    audio_path = tmp / (audio_file.filename or "audio.mp3")
    img_dir = tmp / "images"
    img_dir.mkdir()

    with open(md_path, "wb") as f:
        f.write(md_file.file.read())
    with open(audio_path, "wb") as f:
        f.write(audio_file.file.read())

    for im in sorted(image_files, key=lambda x: _natural_sort_key(x.filename or "")):
        if im.filename:
            with open(img_dir / im.filename, "wb") as f:
                f.write(im.file.read())
    return md_path, audio_path, img_dir


@app.get("/", response_class=HTMLResponse)
def index():
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AutoCut — 智能语义视频</title>
  <style>
    * { box-sizing: border-box; }
    body { font-family: system-ui, sans-serif; max-width: 640px; margin: 2rem auto; padding: 0 1rem; }
    h1 { font-size: 1.5rem; }
    label { display: block; margin-top: 1rem; font-weight: 500; }
    input[type="text"], input[type="file"] { width: 100%; margin-top: 0.25rem; }
    input[type="file"][multiple] { min-height: 2.5rem; }
    button { margin-top: 1.5rem; padding: 0.6rem 1.2rem; font-size: 1rem; background: #2563eb; color: #fff; border: none; border-radius: 6px; cursor: pointer; }
    button:hover { background: #1d4ed8; }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    .msg { margin-top: 1rem; padding: 0.75rem; border-radius: 6px; }
    .err { background: #fef2f2; color: #b91c1c; }
    .ok { background: #f0fdf4; color: #15803d; }
    .small { font-size: 0.875rem; color: #666; }
  </style>
</head>
<body>
  <h1>AutoCut — 智能语义视频</h1>
  <p class="small">上传 Markdown 逐字稿、音频和图片，一键生成 MP4（无需 Gradio，本机直接访问）。</p>
  <form id="f">
    <label>Markdown 逐字稿 (.md) <input type="file" name="md" accept=".md" required></label>
    <label>音频 (.mp3 / .wav / .m4a) <input type="file" name="audio" accept=".mp3,.wav,.m4a,audio/*" required></label>
    <label>图片（多选，按文件名顺序） <input type="file" name="images" accept=".png,.jpg,.jpeg,.webp,image/*" multiple required></label>
    <label>OpenAI API Key <input type="text" name="api_key" placeholder="sk-... 或留空使用环境变量"></label>
    <label>匹配策略 <select name="match_strategy">
      <option value="auto">自动（按文件名检测）</option>
      <option value="filename_first">文件名文本优先</option>
      <option value="index_only">序号兜底</option>
      <option value="clip">CLIP 语义</option>
    </select></label>
    <label>匹配阈值 (0.3~0.8) <input type="number" name="match_threshold" min="0.3" max="0.8" step="0.1" value="0.5"></label>
    <label><input type="checkbox" name="greedy" value="1"> 贪心匹配（每张图可重复使用）</label>
    <label>输出文件名 <input type="text" name="out" value="autocut_output.mp4" placeholder="autocut_output.mp4"></label>
    <button type="submit" id="btn">生成 MP4</button>
  </form>
  <div id="msg"></div>
  <script>
    document.getElementById("f").onsubmit = async (e) => {
      e.preventDefault();
      const btn = document.getElementById("btn");
      const msg = document.getElementById("msg");
      btn.disabled = true;
      msg.className = "msg"; msg.textContent = "处理中（Whisper → LLM → 渲染），请稍候...";
      const fd = new FormData(e.target);
      try {
        const r = await fetch("/run", { method: "POST", body: fd });
        const blob = await r.blob();
        if (!r.ok) {
          const t = await blob.text();
          msg.className = "msg err"; msg.textContent = t || "生成失败";
          btn.disabled = false;
          return;
        }
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = fd.get("out") || "autocut_output.mp4";
        a.click();
        URL.revokeObjectURL(a.href);
        let okText = "已生成并开始下载。";
        const rate = r.headers.get("X-Match-Success-Rate"), needConfirm = r.headers.get("X-Match-Need-Confirm"), orderWarning = r.headers.get("X-Match-Order-Warning");
        if (rate != null) okText += " 匹配成功率 " + rate + "%，" + (needConfirm || "0") + " 处需确认。";
        if (orderWarning) okText += " " + decodeURIComponent(orderWarning);
        msg.className = "msg ok"; msg.textContent = okText;
      } catch (err) {
        msg.className = "msg err"; msg.textContent = err.message || "请求失败";
      }
      btn.disabled = false;
    };
  </script>
</body>
</html>
"""


@app.post("/run")
async def run(
    md: UploadFile = File(..., description="Markdown"),
    audio: UploadFile = File(..., description="Audio"),
    images: list[UploadFile] = File(..., description="Images"),
    api_key: str = Form(""),
    match_strategy: str = Form("auto"),
    match_threshold: str = Form("0.5"),
    greedy: bool = Form(False),
    out: str = Form("autocut_output.mp4"),
):
    from urllib.parse import quote
    from fastapi.responses import PlainTextResponse
    if not images:
        return PlainTextResponse("请至少上传一张图片", status_code=400)
    out_name = (out or "autocut_output").strip()
    if not out_name.endswith(".mp4"):
        out_name += ".mp4"
    try:
        md_path, audio_path, img_dir = _save_uploads(md, audio, images)
        tmp = md_path.parent
        sent_path = tmp / "sentences.json"
        edl_path = tmp / "edl.json"
        out_path = tmp / out_name

        from .whisper_align import run_sprint1_pipeline
        from .pipeline_s2 import run_sprint2_pipeline
        from .render_edl import render_edl_to_mp4

        run_sprint1_pipeline(md_path, audio_path, whisper_model="base", output_json_path=sent_path)
        edl = run_sprint2_pipeline(
            sent_path, img_dir,
            output_edl_path=edl_path,
            openai_api_key=api_key or None,
            match_strategy=(match_strategy or "auto").strip().lower(),
            filename_match_threshold=_parse_threshold(match_threshold),
            exclusive_match=not greedy,
        )
        render_edl_to_mp4(edl_path, audio_path, out_path, image_folder=img_dir)
        headers = {}
        report = edl.get("match_report") or {}
        if report:
            headers["X-Match-Success-Rate"] = str(report.get("success_rate_pct", ""))
            headers["X-Match-Need-Confirm"] = str(report.get("need_confirm_count", ""))
            if report.get("order_warning"):
                headers["X-Match-Order-Warning"] = quote(report["order_warning"])
        return FileResponse(out_path, filename=out_name, media_type="video/mp4", headers=headers)
    except Exception as e:
        return PlainTextResponse(str(e), status_code=500)


def main():
    import argparse
    p = argparse.ArgumentParser(description="AutoCut 简易网页（无 Gradio）")
    p.add_argument("--host", default="0.0.0.0", help="Bind address")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    print(f"AutoCut 简易版: http://{args.host}:{args.port}")
    print("在浏览器打开上述地址即可使用。")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
