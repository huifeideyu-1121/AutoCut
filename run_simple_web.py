#!/usr/bin/env python3
"""启动 AutoCut 简易网页版（无 Gradio，无 localhost 检测）。"""
import os
import signal
import sys
# 避免 fork 后 tokenizers 并行导致卡顿与 Ctrl+C 无响应
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
from autocut.simple_server import main


def _exit_on_sigint(*_):
    """Ctrl+C 时立即退出，避免 asyncio 取消任务时刷 CancelledError 栈."""
    print("\n收到 Ctrl+C，正在退出...")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, _exit_on_sigint)
    main()
