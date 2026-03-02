"""图片扫描与自然排序测试。"""
import tempfile
from pathlib import Path

from autocut.images import scan_image_folder, IMAGE_EXTENSIONS


def test_scan_image_folder_natural_sort():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "img_2.png").touch()
        (root / "img_10.png").touch()
        (root / "img_1.png").touch()
        paths = scan_image_folder(root)
        names = [p.name for p in paths]
        assert names == ["img_1.png", "img_2.png", "img_10.png"]


def test_scan_ignores_non_image():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "a.png").touch()
        (root / "b.txt").touch()
        (root / "c.jpg").touch()
        paths = scan_image_folder(root)
        assert len(paths) == 2
        assert {p.name for p in paths} == {"a.png", "c.jpg"}
