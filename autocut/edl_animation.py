"""
EDL 动效扩展：为每个 clip 写入 layers、animation（含溢出处理与简单文案）。
使用区域遮罩渐显方案：detect_regions 检测 bbox + inpaint 背景，渲染时用矩形遮罩揭露。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .animation_templates import compute_animation_plan
from .layers import detect_regions
from .images import detect_image_style


def enrich_edl_with_animation(
    edl: dict,
    image_folder: str | Path | None = None,
    run_separation: bool = False,
    layers_base_dir: str | Path | None = None,
) -> dict:
    """
    在原 EDL 上为每个 clip 增加 layers、animation 字段（不删改已有字段）。
    run_separation: True 时执行区域检测 + inpaint 背景；False 时每 clip 仅单图层。
    layers_base_dir: 存放 inpainted 背景 PNG 的基目录。
    """
    base = Path(image_folder) if image_folder else Path(".")
    segments = edl.get("segments") or []
    for seg in segments:
        for c in seg.get("clips") or []:
            img_path = c.get("image_path") or c.get("image")
            if not img_path:
                continue
            path = Path(img_path)
            if not path.is_absolute():
                path = (base / path).resolve()
            duration = float(c.get("end_time", 0)) - float(c.get("start_time", 0))
            if duration <= 0:
                duration = 3.0

            image_type = c.get("image_type") or detect_image_style(path, use_image_hint=True)
            c["image_type"] = image_type

            layers: list[dict] = []
            if run_separation and layers_base_dir:
                out_dir = Path(layers_base_dir) / f"clip_{c.get('clip_id', 0)}"
                result = detect_regions(path, output_dir=out_dir, image_type=image_type)
                regions = result.get("regions") or []
                bg_file = result.get("background_file", str(path))
                orig_file = result.get("original_file", str(path))

                label_map = result.get("label_map_file", "")

                if regions:
                    layers.append({"id": "bg", "type": "background", "file": bg_file,
                                   "label_map_file": label_map})
                    for r in regions:
                        layers.append({
                            "id": r["id"],
                            "type": r["type"],
                            "file": orig_file,
                            "bbox": r["bbox"],
                        })
                else:
                    layers = [{"id": "full", "type": "background", "file": str(path)}]
            else:
                layers = [{"id": "full", "type": "background", "file": str(path)}]

            c["layers"] = layers
            plan = compute_animation_plan(layers, image_type, duration, template_override=None)
            c["animation"] = {
                "template": plan.get("template", "fade_only"),
                "overflow_action": plan.get("overflow_action", "none"),
                "sequence": plan.get("sequence", []),
                "total_animation_time": plan.get("total_animation_time", 0),
                "static_hold_time": plan.get("static_hold_time", 0),
                "overflow_message": plan.get("overflow_message", "无"),
            }
            if plan.get("compression_ratio") is not None:
                c["animation"]["compression_ratio"] = plan["compression_ratio"]
    return edl
