"""
CLIP 图文匹配：按顺序 + 语义将图片分配到语义段。
段内多图时按语义（子句/关键词与图相似度）分配子时长顺序，不简单均分。
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch  # type: ignore


def _load_clip():
    try:
        from transformers import CLIPModel, CLIPProcessor
        from PIL import Image
    except ImportError:
        raise RuntimeError("transformers and Pillow required. Install: pip install transformers pillow torch")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return model, processor


def _encode_images(model: Any, processor: Any, image_paths: list[Path], batch_size: int = 32) -> torch.Tensor:
    from PIL import Image
    feats = []
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i : i + batch_size]
        images = [Image.open(p).convert("RGB") for p in batch_paths]
        inputs = processor(images=images, return_tensors="pt", padding=True)
        with torch.no_grad():
            out = model.get_image_features(**inputs.to(model.device))
        feats.append(out)
    return torch.cat(feats, dim=0)


def _encode_text(model: Any, processor: Any, text: str) -> torch.Tensor:
    inputs = processor(text=[text], return_tensors="pt", padding=True)
    with torch.no_grad():
        out = model.get_text_features(**inputs.to(model.device))
    return out.squeeze(0)


def _similarity(text_feat: torch.Tensor, image_feats: torch.Tensor) -> torch.Tensor:
    """Cosine similarity: (1, dim) @ (N, dim).T -> (N,)"""
    text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
    image_feats = image_feats / image_feats.norm(dim=-1, keepdim=True)
    return (text_feat.unsqueeze(0) @ image_feats.T).squeeze(0)


def assign_images_to_segments(
    segments: list[dict],
    image_paths: list[Path],
    model: Any = None,
    processor: Any = None,
) -> tuple[list[list[int]], int]:
    """
    按顺序 + 语义将图片分配到各段。
    segments: [{"start_time", "end_time", "text"}, ...]
    image_paths: 已按自然排序的图片路径列表。
    返回: (assignments, unused_count)
    assignments[i] = 该段分配到的图片在 image_paths 中的下标列表。
    """
    if not segments or not image_paths:
        return [[]] * len(segments) if segments else [], len(image_paths)

    if model is None or processor is None:
        model, processor = _load_clip()
    device = next(model.parameters()).device

    image_feats = _encode_images(model, processor, image_paths).to(device)
    n_images = len(image_paths)
    assignments: list[list[int]] = []
    idx = 0

    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            assignments.append([])
            continue
        text_feat = _encode_text(model, processor, text).to(device)
        seg_images: list[int] = []

        while idx < n_images:
            # 当前段与当前图的相似度
            sim_current = _similarity(text_feat, image_feats[idx : idx + 1]).item()
            # 下一段（若存在）与当前图的相似度
            sim_next = -1.0
            if len(assignments) + 1 < len(segments):
                next_text = (segments[len(assignments) + 1].get("text") or "").strip()
                if next_text:
                    next_feat = _encode_text(model, processor, next_text).to(device)
                    sim_next = _similarity(next_feat, image_feats[idx : idx + 1]).item()

            # 当前段至少拿一张；若下一段更适配当前图则截断
            if seg_images and sim_next > sim_current:
                break
            seg_images.append(idx)
            idx += 1
            # 若已明显偏向下一段则停（可选：再检查下一张图是否更属下一段）
            if idx < n_images and sim_next > sim_current:
                break

        assignments.append(seg_images)

    unused = n_images - idx
    return assignments, max(0, unused)


def subduration_by_semantic(
    segment_text: str,
    image_indices: list[int],
    image_paths: list[Path],
    segment_start: float,
    segment_end: float,
    model: Any,
    processor: Any,
) -> list[tuple[int, float, float]]:
    """
    段内多图：按语义分配子时长（不简单均分）。
    将 segment_text 拆成若干子句/短语，与每张图算相似度，按权重分配时长。
    返回: [(image_idx, start, end), ...]，start/end 为该图在此段内的起止时间。
    """
    if not image_indices or segment_end <= segment_start:
        return []
    duration = segment_end - segment_start
    if len(image_indices) == 1:
        return [(image_indices[0], segment_start, segment_end)]

    # 简单子句拆分：按 . ! ? 或逗号
    parts = re.split(r"[.!?,]", segment_text)
    parts = [p.strip() for p in parts if p.strip()]
    n_imgs = len(image_indices)
    if len(parts) < n_imgs:
        # 按字符均分为 n_imgs 段
        step = max(1, len(segment_text) // n_imgs)
        parts = [segment_text[i * step : (i + 1) * step].strip() or segment_text[:20] for i in range(n_imgs)]
    if not parts:
        parts = [segment_text]

    device = next(model.parameters()).device
    # 每张图的语义权重：与各子句的最大或平均相似度
    weights = []
    for i in image_indices:
        img_feat = _encode_images(model, processor, [image_paths[i]]).squeeze(0).to(device)
        sims = []
        for p in parts[: len(image_indices)]:
            txt_feat = _encode_text(model, processor, p).to(device)
            s = _similarity(txt_feat, img_feat.unsqueeze(0)).item()
            sims.append(s)
        weights.append(max(sims) if sims else 1.0)

    total_w = sum(weights)
    if total_w <= 0:
        weights = [1.0] * len(image_indices)
        total_w = len(image_indices)
    t = segment_start
    out: list[tuple[int, float, float]] = []
    for k, idx in enumerate(image_indices):
        w = weights[k] / total_w
        seg_len = duration * w
        out.append((idx, t, t + seg_len))
        t += seg_len
    # 最后一帧对齐到 segment_end 避免浮点误差
    if out:
        out[-1] = (out[-1][0], out[-1][1], segment_end)
    return out
