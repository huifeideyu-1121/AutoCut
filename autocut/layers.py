"""
元素分离与区域检测。
- detect_regions(): 区域遮罩渐显方案 — 检测 bounding box + inpaint 背景，不拆图层。
- separate_image_to_layers(): 旧图层抠图方案（保留向后兼容）。
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

LAYER_TYPES = ("background", "character", "bubble", "text_block", "icon")
LayerType = Literal["background", "character", "bubble", "text_block", "icon"]


# ---------------------------------------------------------------------------
# 区域遮罩渐显（新方案）
# ---------------------------------------------------------------------------

def _classify_component(
    c: dict, i: int, area: int, w: int, h: int,
) -> LayerType:
    """按面积、位置、纵横比对单个连通域分类。"""
    a_ratio = c["area"] / area
    aspect = c["width"] / (c["height"] + 1e-6)
    in_center = (0.2 * w <= c["cx"] <= 0.8 * w and 0.2 * h <= c["cy"] <= 0.8 * h)
    if i == 0 and a_ratio > 0.25:
        return "text_block" if (aspect > 1.2 or aspect < 0.8) else "bubble"
    if a_ratio < 0.05 and max(c["width"], c["height"]) < 0.15 * max(w, h):
        return "icon"
    if in_center and (aspect > 2.5 or aspect < 0.4) and a_ratio < 0.2:
        return "character"
    if aspect > 1.5 or aspect < 0.67:
        return "text_block"
    return "bubble"


def _merge_nearby_components(
    components: list[dict], merge_distance: float, img_w: int, img_h: int,
) -> list[dict]:
    """将距离很近的小连通域合并为一个更大的区域，减少碎片。"""
    if len(components) <= 1:
        return components
    merged: list[dict] = []
    used = [False] * len(components)
    diag = (img_w ** 2 + img_h ** 2) ** 0.5
    threshold = merge_distance * diag

    for i, c in enumerate(components):
        if used[i]:
            continue
        group = [c]
        used[i] = True
        for j in range(i + 1, len(components)):
            if used[j]:
                continue
            dist = ((c["cx"] - components[j]["cx"]) ** 2 + (c["cy"] - components[j]["cy"]) ** 2) ** 0.5
            if dist < threshold:
                group.append(components[j])
                used[j] = True
        if len(group) == 1:
            merged.append(c)
        else:
            x0 = min(g["x"] for g in group)
            y0 = min(g["y"] for g in group)
            x1 = max(g["x"] + g["width"] for g in group)
            y1 = max(g["y"] + g["height"] for g in group)
            merged.append({
                "area": sum(g["area"] for g in group),
                "x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0,
                "cx": (x0 + x1) / 2, "cy": (y0 + y1) / 2,
                "label": group[0]["label"],
                "_merged_labels": [g["label"] for g in group],
            })
    return merged


def _fill_background_by_sampling(
    img, bin_inv, regions: list[dict], w: int, h: int,
):
    """
    用采样真实背景色填充前景区域，代替 cv2.inpaint。
    对每个前景 bbox，采样其外围像素的中位色来填充，确保与原图背景完全一致。
    非前景区域保留原始像素不做任何修改。
    """
    import cv2
    import numpy as np

    bg = img.copy()
    pad = 8
    sample_margin = 25

    # 构建前景掩码（所有 bbox 区域 + bin_inv 前景像素）
    fg_mask = np.zeros((h, w), dtype=np.uint8)
    for r in regions:
        rx, ry, rw, rh = r["bbox"]
        y0, y1 = max(0, ry - pad), min(h, ry + rh + pad)
        x0, x1 = max(0, rx - pad), min(w, rx + rw + pad)
        fg_mask[y0:y1, x0:x1] = 255
    fg_mask[bin_inv > 0] = 255

    # 全图 fallback 颜色（非前景像素的中位色）
    global_bg_pixels = img[fg_mask == 0]
    if len(global_bg_pixels) > 0:
        global_median = np.median(global_bg_pixels.reshape(-1, 3).astype(np.float64), axis=0).astype(np.uint8)
    else:
        global_median = np.array([255, 255, 255], dtype=np.uint8)

    for r in regions:
        rx, ry, rw, rh = r["bbox"]
        fill_y0 = max(0, ry - pad)
        fill_y1 = min(h, ry + rh + pad)
        fill_x0 = max(0, rx - pad)
        fill_x1 = min(w, rx + rw + pad)

        # 采样区域：填充区域向外扩展 sample_margin
        sy0 = max(0, fill_y0 - sample_margin)
        sy1 = min(h, fill_y1 + sample_margin)
        sx0 = max(0, fill_x0 - sample_margin)
        sx1 = min(w, fill_x1 + sample_margin)

        # 用 numpy 掩码提取外围非前景像素
        sample_region = img[sy0:sy1, sx0:sx1]
        sample_fg = fg_mask[sy0:sy1, sx0:sx1]
        # 排除填充区域本身，只保留外围
        fill_within = np.zeros_like(sample_fg)
        fy0_rel, fy1_rel = fill_y0 - sy0, fill_y1 - sy0
        fx0_rel, fx1_rel = fill_x0 - sx0, fill_x1 - sx0
        fill_within[fy0_rel:fy1_rel, fx0_rel:fx1_rel] = 255
        ring_mask = (fill_within == 0) & (sample_fg == 0)

        ring_pixels = sample_region[ring_mask]
        if len(ring_pixels) > 10:
            median_color = np.median(ring_pixels.reshape(-1, 3).astype(np.float64), axis=0).astype(np.uint8)
        else:
            median_color = global_median

        bg[fill_y0:fill_y1, fill_x0:fill_x1] = median_color

    return bg


def detect_regions(
    image_path: str | Path,
    output_dir: str | Path | None = None,
    image_type: str = "unknown",
) -> dict:
    """
    区域遮罩渐显：检测前景元素 bounding box + cv2.inpaint 生成干净背景。
    不拆图层，不修改原图——渲染时通过矩形 alpha 遮罩控制揭露。

    返回 {"regions": [...], "background_file": str, "original_file": str}。
    regions 中每项: {"id", "type", "bbox": [x, y, w, h]}。
    检测失败时 regions 为空列表（调用方退化为整图入场）。
    """
    path = Path(image_path)
    if not path.is_file():
        return {"regions": [], "background_file": str(path), "original_file": str(path)}

    try:
        import cv2
        import numpy as np
    except ImportError:
        return {"regions": [], "background_file": str(path), "original_file": str(path)}

    try:
        img = cv2.imread(str(path))
        if img is None:
            return {"regions": [], "background_file": str(path), "original_file": str(path)}
        h, w = img.shape[:2]
        area = h * w

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, dark_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        _, color_mask = cv2.threshold(hsv[:, :, 1], 40, 255, cv2.THRESH_BINARY)
        bin_inv = cv2.bitwise_or(dark_mask, color_mask)
        # 较大膨胀核桥接相邻字母/笔画间隙，使同行文字合并为一个区域
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        bin_inv = cv2.dilate(bin_inv, kernel, iterations=2)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bin_inv)
        if num_labels <= 1:
            return {"regions": [], "background_file": str(path), "original_file": str(path)}

        components = []
        for i in range(1, num_labels):
            a = int(stats[i, cv2.CC_STAT_AREA])
            bx, by = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
            bw, bh = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
            cx, cy = float(centroids[i][0]), float(centroids[i][1])
            components.append({
                "area": a, "x": bx, "y": by, "width": bw, "height": bh,
                "cx": cx, "cy": cy, "label": i,
            })

        min_area = max(50, area * 0.001)
        valid = [c for c in components if c["area"] >= min_area]
        if not valid:
            return {"regions": [], "background_file": str(path), "original_file": str(path)}

        valid = _merge_nearby_components(valid, merge_distance=0.12, img_w=w, img_h=h)
        valid.sort(key=lambda c: -c["area"])

        regions: list[dict] = []
        for i, c in enumerate(valid):
            rtype = _classify_component(c, i, area, w, h)
            label_ids = c.get("_merged_labels", [c["label"]])
            regions.append({
                "id": f"region_{i}",
                "type": rtype,
                "bbox": [c["x"], c["y"], c["width"], c["height"]],
                "_label_ids": label_ids,
            })

        if image_type == "title_card":
            regions.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))
        else:
            regions.sort(key=lambda r: -r["bbox"][2] * r["bbox"][3])
            if len(regions) > 1:
                main = regions[0]["bbox"]
                mcx = main[0] + main[2] / 2
                mcy = main[1] + main[3] / 2
                rest = regions[1:]
                rest.sort(key=lambda r: (
                    (r["bbox"][0] + r["bbox"][2] / 2 - mcx) ** 2
                    + (r["bbox"][1] + r["bbox"][3] / 2 - mcy) ** 2
                ))
                regions = [regions[0]] + rest

        bg_file = str(path)
        label_map_file = ""
        if output_dir:
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)

            # 构建区域标签图：像素值 = 区域编号+1（0=不属于任何区域）
            region_label_map = np.zeros((h, w), dtype=np.uint8)
            for ri, r in enumerate(regions):
                for lid in r["_label_ids"]:
                    region_label_map[labels == lid] = ri + 1
                # bbox 内未被连通域覆盖的前景像素也归入该区域
                rx, ry, rw, rh = r["bbox"]
                bbox_slice = region_label_map[ry:ry+rh, rx:rx+rw]
                bin_slice = bin_inv[ry:ry+rh, rx:rx+rw]
                bbox_slice[(bin_slice > 0) & (bbox_slice == 0)] = ri + 1
            label_map_path = out_dir / "region_labels.png"
            cv2.imwrite(str(label_map_path), region_label_map)
            label_map_file = str(label_map_path.resolve())

            bg = _fill_background_by_sampling(img, bin_inv, regions, w, h)
            bg_path = out_dir / "background_clean.png"
            cv2.imwrite(str(bg_path), bg)
            bg_file = str(bg_path.resolve())

        for r in regions:
            r.pop("_label_ids", None)

        return {
            "regions": regions,
            "background_file": bg_file,
            "original_file": str(path.resolve()),
            "label_map_file": label_map_file,
        }
    except Exception:
        return {"regions": [], "background_file": str(path), "original_file": str(path), "label_map_file": ""}


# ---------------------------------------------------------------------------
# 旧方案（保留向后兼容，不再被主流程调用）
# ---------------------------------------------------------------------------

def separate_image_to_layers(
    image_path: str | Path,
    output_dir: str | Path | None = None,
) -> list[dict]:
    """旧图层抠图方案，保留向后兼容。新代码应使用 detect_regions()。"""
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
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        bin_inv = cv2.dilate(bin_inv, kernel)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bin_inv)
        if num_labels <= 1:
            return _full_image_layer(path)

        components = []
        for i in range(1, num_labels):
            a = stats[i, cv2.CC_STAT_AREA]
            x, y, ww, hh = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            cx, cy = centroids[i]
            components.append({"area": a, "x": x, "y": y, "width": ww, "height": hh, "cx": cx, "cy": cy, "label": i})
        components.sort(key=lambda c: -c["area"])

        min_area = max(50, area * 0.001)
        valid = [c for c in components if c["area"] >= min_area]
        if len(valid) <= 1:
            return _full_image_layer(path)

        layers_spec: list[tuple[str, LayerType]] = []
        for i, c in enumerate(valid):
            ltype = _classify_component(c, i, area, w, h)
            layers_spec.append((f"{ltype}_{i}", ltype))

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
            mask = (labels == c["label"]).astype(np.uint8) * 255
            mask_all = np.maximum(mask_all, mask)
            out_dir.mkdir(parents=True, exist_ok=True)
            rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
            rgba[:, :, 3] = mask
            out_path = out_dir / f"{lid}.png"
            cv2.imwrite(str(out_path), rgba)
            result.append({"id": lid, "type": ltype, "file": str(out_path.resolve())})

        bg = img.copy()
        bg[mask_all > 0] = [255, 255, 255]
        bg_rgba = cv2.cvtColor(bg, cv2.COLOR_BGR2BGRA)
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
