"""
EDL 动效扩展：为每个 clip 写入 layers、animation（含溢出处理与简单文案）。
元素分离与动效编排在服务端完成；前端仅展示类型、溢出标记、切换模板/关闭。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .animation_templates import compute_animation_plan
from .layers import separate_image_to_layers
from .images import detect_image_style


def enrich_edl_with_animation(
    edl: dict,
    image_folder: str | Path | None = None,
    run_separation: bool = False,
    layers_base_dir: str | Path | None = None,
) -> dict:
    """
    在原 EDL 上为每个 clip 增加 layers、animation 字段（不删改已有字段）。
    run_separation: 是否执行元素分离；为 False 时每 clip 仅单图层（整图）。
    layers_base_dir: run_separation 为 True 时，各 clip 的图层 PNG 写出到此目录下 clip_<id> 子目录。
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

            image_type = c.get("image_type") or detect_image_style(path, use_image_hint=False)
            c["image_type"] = image_type

            layers: list[dict] = []
            if run_separation and layers_base_dir:
                out_dir = Path(layers_base_dir) / f"clip_{c.get('clip_id', len(layers))}"
                layers = separate_image_to_layers(path, output_dir=out_dir)
                for lay in layers:
                    lay["file"] = str(Path(lay["file"]).resolve())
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
