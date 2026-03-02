#!/usr/bin/env python3
"""Launch AutoCut Gradio UI. Usage: python run_app.py [--port 7860] [--share]"""
import os
# 避免 fork 后 tokenizers 并行导致卡顿与 Ctrl+C 无响应
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
# 禁用 Gradio 联网统计，避免在代理环境下触发 403 导致 500
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import argparse
from autocut.app import launch

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="Enable public gradio.live link (may cause Internal Server Error under proxy)")
    parser.add_argument("--no-share", action="store_true", help="Use localhost only (default, recommended)")
    parser.add_argument("--port", type=int, default=7860, help="Server port")
    args = parser.parse_args()
    share = args.share and not args.no_share
    if not share:
        print("AutoCut: 仅本机访问。请在浏览器打开: http://127.0.0.1:%s" % args.port)
    launch(share=share, server_port=args.port)
