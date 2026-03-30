"""
后端进度日志：同时写 stderr 和进度文件，便于在任意终端用 tail -f 查看。
Gradio 队列 worker 的 stdout 可能不连到启动 run_app.py 的终端，故用文件保证可见。
同时写 /tmp 与项目目录下两份，避免 worker 环境里 /tmp 不可写导致看不到进度。
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

_PROGRESS_NAME = "autocut_progress.txt"
# 主路径：/tmp（macOS/Linux）或 TEMP（Windows）
PROGRESS_FILE = Path("/tmp") / _PROGRESS_NAME if sys.platform != "win32" else Path(tempfile.gettempdir()) / _PROGRESS_NAME


def _project_progress_file() -> Path | None:
    """项目目录下的进度文件（与 run_app.py 同级的 autocut_progress.txt），worker 通常可写。"""
    try:
        # progress_log 在 autocut/ 下，上级即项目根
        root = Path(__file__).resolve().parent.parent
        return root / _PROGRESS_NAME
    except Exception:
        return None


def ensure_progress_file() -> None:
    """启动时调用，确保进度文件存在，用户可提前 tail -f 而不报 No such file。"""
    hint = "# AutoCut 进度文件\n# 点击 Run Analysis 后，此处会追加实时步骤（保存文件 → Whisper → 分段匹配 → 完成）。\n"
    for p in (PROGRESS_FILE, _project_progress_file()):
        if p is None:
            continue
        try:
            if not p.exists():
                p.write_text(hint, encoding="utf-8")
        except Exception:
            pass


def log_progress(msg: str) -> None:
    """写入 stderr 并追加到进度文件（/tmp + 项目目录）。分析/渲染时调用。"""
    msg = msg.strip()
    if not msg:
        return
    # Gradio 队列 worker / 子进程里 stderr 可能已断开，print 会报 [Errno 32] Broken pipe
    try:
        print(msg, file=sys.stderr, flush=True)
    except OSError:
        pass
    for p in (PROGRESS_FILE, _project_progress_file()):
        if p is None:
            continue
        try:
            with open(p, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
                f.flush()
        except Exception:
            pass
