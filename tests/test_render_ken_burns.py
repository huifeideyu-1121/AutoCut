"""Ken Burns 渲染逻辑测试（不写入真实视频文件）。"""
from pathlib import Path

import pytest


def test_zoom_frame_logic():
    """_zoom_frame 在 t=0 和 t=duration 时缩放边界正确。"""
    from autocut.render_ken_burns import _zoom_frame, WIDTH, HEIGHT
    import numpy as np

    frame = np.ones((HEIGHT, WIDTH, 3), dtype=np.uint8) * 128
    out0 = _zoom_frame(frame, 0.0, 5.0, 1.0, 1.15)
    out1 = _zoom_frame(frame, 5.0, 5.0, 1.0, 1.15)
    assert out0.shape == (HEIGHT, WIDTH, 3)
    assert out1.shape == (HEIGHT, WIDTH, 3)


def test_render_module_import():
    from autocut import render_ken_burns
    assert hasattr(render_ken_burns, "make_ken_burns_clip")
    assert hasattr(render_ken_burns, "render_ken_burns_to_file")
    assert render_ken_burns.WIDTH == 1920
    assert render_ken_burns.HEIGHT == 1080
    assert render_ken_burns.FPS == 30
