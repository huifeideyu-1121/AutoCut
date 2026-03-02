"""
元素分离（图层拆解）原型：单张高对比度简笔画/标题卡 → 图层清单 + 可选 PNG 输出。
PRD 2.6.3：background / character / bubble / text_block / icon；分离失败退化为单图层。
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

# 图层类型与 PRD 一致
LAYER_TYPES = ("background", "character", "bubble", "text_block", "icon")
LayerType = Literal["background", "character", "bubble", "text_block", "icon"]


def separate_image_to_layers(
    image_path: str | Path,
    output_dir: str | Path | None = None,
) -> list[dict]:
    """
    将单张图片拆分为图层清单。高对比度图（黑线/深色前景 + 浅色背景）适用。
    返回 list[{"id": str, "type": LayerType, "file": str}]，file 为图层图路径或原图路径。
    output_dir: 若提供则写出各图层 PNG（背景为去前景后的图，其余为透明底前景）；否则仅返回清单，多图层时 file 为临时路径或原图（退化时）。
    """
    path = Path(image_path)
    if not path.is_file():
        return _full_image_layer(path)

    try:
        import cv2
        import numpy as np
    except ImportError:
        return _full_image_layer(path)

    try:
        img = cv2.imread(str(path))
        if img is None:
            return _full_image_layer(path)
        h, w = img.shape[:2]
        area = h * w
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, bin_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bin_inv)
        if num_labels <= 1:
            return _full_image_layer(path)

        # 收集前景成分（忽略 label 0 背景）
        components = []
        for i in range(1, num_labels):
            a = stats[i, cv2.CC_STAT_AREA]
            x, y, ww, hh = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            cx, cy = centroids[i]
            components.append({
                "area": a,
                "x": x, "y": y, "width": ww, "height": hh,
                "cx": cx, "cy": cy,
                "label": i,
            })
        components.sort(key=lambda c: -c["area"])

        # 过小成分合并到最近大成分或忽略；仅保留有效前景数
        min_area = max(50, area * 0.001)
        valid = [c for c in components if c["area"] >= min_area]
        if len(valid) <= 1:
            return _full_image_layer(path)

        # 简单分类：按面积、位置、纵横比
        layers_spec: list[tuple[str, LayerType]] = []
        for i, c in enumerate(valid):
            a_ratio = c["area"] / area
            aspect = c["width"] / (c["height"] + 1e-6)
            in_center = (0.2 * w <= c["cx"] <= 0.8 * w and 0.2 * h <= c["cy"] <= 0.8 * h)
            # 最大块且占比较大 -> 多为标题/文字块或背景上的大块
            if i == 0 and a_ratio > 0.25:
                if aspect > 1.2 or aspect < 0.8:
                    layers_spec.append((f"text_block_{i}", "text_block"))
                else:
                    layers_spec.append((f"bubble_{i}", "bubble"))
            elif a_ratio < 0.05 and max(c["width"], c["height"]) < 0.15 * max(w, h):
                layers_spec.append((f"icon_{i}", "icon"))
            elif in_center and (aspect > 2.5 or aspect < 0.4) and a_ratio < 0.2:
                layers_spec.append((f"character_{i}", "character"))
            elif aspect > 1.5 or aspect < 0.67:
                layers_spec.append((f"text_block_{i}", "text_block"))
            else:
                layers_spec.append((f"bubble_{i}", "bubble"))

        out_dir = Path(output_dir) if output_dir else None
        if not out_dir:
            return _full_image_layer(path)

        result: list[dict] = []
        mask_all = np.zeros((h, w), dtype=np.uint8)
        for (lid, ltype) in layers_spec:
            idx = int(lid.split("_")[-1]) if "_" in lid else 0
            if idx >= len(valid):
                continue
            c = valid[idx]
            lab = c["label"]
            mask = (labels == lab).astype(np.uint8) * 255
            mask_all = np.maximum(mask_all, mask)
            out_dir.mkdir(parents=True, exist_ok=True)
            rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
            rgba[:, :, 3] = mask
            out_path = out_dir / f"{lid}.png"
            cv2.imwrite(str(out_path), rgba)
            result.append({"id": lid, "type": ltype, "file": str(out_path.resolve())})

        bg_rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        bg_rgba[:, :, 3] = 255
        bg_path = out_dir / "background.png"
        cv2.imwrite(str(bg_path), bg_rgba)
        result.insert(0, {"id": "bg", "type": "background", "file": str(bg_path.resolve())})
        return result
    except Exception:
        return _full_image_layer(path)


def _full_image_layer(path: Path) -> list[dict]:
    """分离失败时退回单图层：整图作为 background。"""
    return [
        {"id": "full", "type": "background", "file": str(path.resolve()) if path.is_file() else str(path)},
    ]
