"""EDL 组装测试（不依赖 CLIP/API）。"""
from pathlib import Path

from autocut.edl_build import build_edl, _cap_transition_duration


def test_cap_transition_duration():
    assert _cap_transition_duration(10.0, 0.5) == 0.5
    assert _cap_transition_duration(1.0, 0.5) == 0.4  # 40% of 1.0
    assert _cap_transition_duration(2.0, 10.0) == 0.8


def test_build_edl_single_clip_per_segment():
    segments = [
        {"start_time": 0.0, "end_time": 2.0, "text": "First."},
        {"start_time": 2.0, "end_time": 5.0, "text": "Second."},
    ]
    assignments = [[0], [1]]
    clip_timings = [
        [(0, 0.0, 2.0)],
        [(1, 2.0, 5.0)],
    ]
    image_paths = [Path("img0.png"), Path("img1.png")]
    edl = build_edl(segments, assignments, clip_timings, image_paths)
    assert len(edl["segments"]) == 2
    assert edl["unused_image_count"] == 0
    assert edl["segments"][0]["clips"][0]["image"] == "img0.png"
    assert edl["segments"][0]["clips"][0]["start_time"] == 0.0
    assert edl["segments"][0]["clips"][0]["end_time"] == 2.0
    assert "ken_burns" in edl["segments"][0]["clips"][0]
    assert "transition_in" in edl["segments"][0]["clips"][0]


def test_build_edl_unused_images():
    segments = [{"start_time": 0.0, "end_time": 1.0, "text": "One."}]
    assignments = [[0]]
    clip_timings = [[(0, 0.0, 1.0)]]
    image_paths = [Path("a.png"), Path("b.png"), Path("c.png")]
    edl = build_edl(segments, assignments, clip_timings, image_paths)
    assert edl["unused_image_count"] == 2
