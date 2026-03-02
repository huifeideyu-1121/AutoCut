"""
AutoCut CLI：Sprint 1（md+音频→句子时间戳）、Sprint 2（句子+图片→EDL）。
"""
from __future__ import annotations

import os
# 避免 fork 后 tokenizers 并行导致卡顿与 Ctrl+C 无响应
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import sys
from pathlib import Path


def cmd_sprint1(args: argparse.Namespace) -> int:
    from .whisper_align import run_sprint1_pipeline

    md_path = Path(args.md)
    audio_path = Path(args.audio)
    if not md_path.exists():
        print(f"Error: Markdown not found: {md_path}", file=sys.stderr)
        return 1
    if not audio_path.exists():
        print(f"Error: Audio not found: {audio_path}", file=sys.stderr)
        return 1

    try:
        result = run_sprint1_pipeline(
            md_path, audio_path,
            whisper_model=args.whisper,
            output_json_path=args.out,
        )
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if result.skipped_indices:
        print(f"Skipped {len(result.skipped_indices)} sentence(s): indices {result.skipped_indices}", file=sys.stderr)
    if args.out:
        print(f"Wrote: {args.out}", file=sys.stderr)
    else:
        print(result.to_json())
    return 0


def cmd_sprint2(args: argparse.Namespace) -> int:
    from .pipeline_s2 import run_sprint2_pipeline

    sentences_path = Path(args.sentences)
    image_folder = Path(args.images)
    if not sentences_path.exists():
        print(f"Error: Sentences JSON not found: {sentences_path}", file=sys.stderr)
        return 1
    if not image_folder.is_dir():
        print(f"Error: Image folder not found: {image_folder}", file=sys.stderr)
        return 1

    try:
        edl = run_sprint2_pipeline(
            sentences_path,
            image_folder,
            output_edl_path=args.out,
            openai_api_key=args.api_key,
            match_strategy=getattr(args, "match_strategy", "auto"),
            filename_match_threshold=getattr(args, "filename_threshold", 0.5),
            segment_granularity=getattr(args, "segment_granularity", "standard"),
            exclusive_match=not getattr(args, "exclusive_match_false", False),
        )
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if edl.get("unused_image_count", 0) > 0:
        print(f"Unused images: {edl['unused_image_count']} (see EDL)", file=sys.stderr)
    if args.out:
        print(f"Wrote EDL: {args.out}", file=sys.stderr)
    else:
        import json
        print(json.dumps(edl, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    parser = argparse.ArgumentParser(description="AutoCut: transcript + audio + images → EDL")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # Sprint 1
    p1 = sub.add_parser("s1", help="Sprint 1: Markdown + Audio → sentence timestamps JSON")
    p1.add_argument("--md", required=True, help="Path to Markdown transcript")
    p1.add_argument("--audio", required=True, help="Path to audio (.mp3 / .wav / .m4a)")
    p1.add_argument("--out", default=None, help="Output JSON path")
    p1.add_argument("--whisper", default="base", choices=["tiny", "base", "small", "medium", "large"])
    p1.set_defaults(func=cmd_sprint1)

    # Sprint 2
    p2 = sub.add_parser("s2", help="Sprint 2: Sentences JSON + image folder → EDL")
    p2.add_argument("--sentences", required=True, help="Path to sentences JSON (from s1)")
    p2.add_argument("--images", required=True, help="Path to image folder (natural sort by filename)")
    p2.add_argument("--out", default=None, help="Output EDL JSON path")
    p2.add_argument("--api-key", default=None, help="OpenAI API key (or set OPENAI_API_KEY)")
    p2.add_argument("--match-strategy", default="auto", choices=["auto", "filename_first", "index_only", "clip"], help="Image matching: auto | filename_first | index_only | clip")
    p2.add_argument("--filename-threshold", type=float, default=0.5, dest="filename_threshold", help="Filename text match threshold (default: 0.5)")
    p2.add_argument("--segment-granularity", default="standard", choices=["fine", "standard", "coarse"], help="Segment granularity: fine | standard | coarse")
    p2.add_argument("--greedy", action="store_true", dest="exclusive_match_false", help="Greedy match (reuse images); default is exclusive (each image once)")
    p2.set_defaults(func=cmd_sprint2)

    # Sprint 3: 单图 Ken Burns 渲染
    p3 = sub.add_parser("s3", help="Sprint 3: One image + Ken Burns → short MP4")
    p3.add_argument("--image", required=True, help="Path to image")
    p3.add_argument("--out", required=True, help="Output MP4 path")
    p3.add_argument("--duration", type=float, default=5.0, help="Duration in seconds (default: 5)")
    p3.add_argument("--effect", default="static", choices=["static", "zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up", "pan_down"])
    p3.set_defaults(func=cmd_sprint3)

    # Sprint 4: EDL + 音频 → 完整 MP4
    p4 = sub.add_parser("s4", help="Sprint 4: EDL + Audio → full MP4")
    p4.add_argument("--edl", required=True, help="Path to EDL JSON")
    p4.add_argument("--audio", required=True, help="Path to audio file")
    p4.add_argument("--out", required=True, help="Output video path (.mp4 / .mov / .webm)")
    p4.add_argument("--images", default=None, help="Image folder (if paths in EDL are relative)")
    p4.add_argument("--resolution", default=None, choices=["720p", "1080p", "2k", "4k"], help="Resolution preset (default: 1080p)")
    p4.add_argument("--fps", type=int, default=30, choices=[24, 30, 60], help="Frame rate (default: 30)")
    p4.add_argument("--format", default="mp4", choices=["mp4", "mov", "webm"], dest="output_format", help="Output format (default: mp4)")
    p4.add_argument("--audio-codec", default="aac", choices=["aac", "mp3"], help="Audio codec (default: aac)")
    p4.set_defaults(func=cmd_sprint4)

    # Sprint 6: 单片段动效渲染（图层 + 模板 → 3~5s 视频）
    p6 = sub.add_parser("anim", help="Sprint 6: One image + template → short animated MP4")
    p6.add_argument("--image", required=True, help="Path to image")
    p6.add_argument("--out", required=True, help="Output MP4 path")
    p6.add_argument("--duration", type=float, default=4.0, help="Duration in seconds (default: 4)")
    p6.add_argument("--template", default="fade_only", help="Template: fade_only | character_slide_in (need --layers-dir)")
    p6.add_argument("--layers-dir", default=None, help="If set, run element separation and use layers (writes PNGs here)")
    p6.add_argument("--resolution", default="720p", choices=["720p", "1080p"], help="Resolution (default: 720p)")
    p6.set_defaults(func=cmd_anim)

    # 一条命令出片：音频 + 图片目录 → MP4（图片驱动分段，无需逐字稿与 API Key）
    pm = sub.add_parser("make", help="One-shot: Audio + Images → MP4 (image-driven, no browser)")
    pm.add_argument("--audio", required=True, help="Path to audio file")
    pm.add_argument("--images", required=True, help="Path to image folder")
    pm.add_argument("--out", default="autocut_output.mp4", help="Output video path (default: autocut_output.mp4)")
    pm.add_argument("--whisper", default="base", choices=["tiny", "base", "small", "medium", "large"])
    pm.add_argument("--match-threshold", type=float, default=0.5, help="Text alignment threshold 0.3~0.8 (default: 0.5)")
    pm.add_argument("--resolution", default=None, choices=["720p", "1080p", "2k", "4k"], help="Output resolution (default: 1080p)")
    pm.add_argument("--fps", type=int, default=30, choices=[24, 30, 60], help="Frame rate")
    pm.add_argument("--format", default="mp4", choices=["mp4", "mov", "webm"], dest="output_format", help="Output format")
    pm.add_argument("--audio-codec", default="aac", choices=["aac", "mp3"], help="Audio codec")
    pm.set_defaults(func=cmd_make)

    args = parser.parse_args()
    return args.func(args)


def cmd_anim(args: argparse.Namespace) -> int:
    """Sprint 6: 单图 + 动效模板 → 短视频。"""
    from .render_animation import render_segment_animation
    from .layers import separate_image_to_layers

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"Error: Image not found: {image_path}", file=sys.stderr)
        return 1
    out_path = Path(args.out)
    duration = max(0.5, getattr(args, "duration", 4.0))
    template = getattr(args, "template", "fade_only")
    layers_dir = getattr(args, "layers_dir", None)
    resolution = getattr(args, "resolution", "720p")
    width, height = (1280, 720) if resolution == "720p" else (1920, 1080)

    if layers_dir:
        layers = separate_image_to_layers(image_path, output_dir=layers_dir)
    else:
        layers = [{"id": "full", "type": "background", "file": str(image_path.resolve())}]
    try:
        render_segment_animation(
            layers,
            template,
            duration,
            out_path,
            fps=30,
            width=width,
            height=height,
        )
        print(f"Wrote: {out_path}", file=sys.stderr)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


def cmd_sprint4(args: argparse.Namespace) -> int:
    from .render_edl import render_edl_to_mp4
    from pathlib import Path
    edl_path = Path(args.edl)
    audio_path = Path(args.audio)
    if not edl_path.exists():
        print(f"Error: EDL not found: {edl_path}", file=sys.stderr)
        return 1
    if not audio_path.exists():
        print(f"Error: Audio not found: {audio_path}", file=sys.stderr)
        return 1
    img_folder = Path(args.images) if args.images else edl_path.parent
    try:
        out = render_edl_to_mp4(
            edl_path, audio_path, args.out,
            image_folder=img_folder,
            resolution=getattr(args, "resolution", None),
            fps=getattr(args, "fps", 30),
            output_format=getattr(args, "output_format", "mp4"),
            audio_codec=getattr(args, "audio_codec", "aac"),
        )
        print(f"Wrote: {out}", file=sys.stderr)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


def cmd_sprint3(args: argparse.Namespace) -> int:
    from .render_ken_burns import render_ken_burns_to_file

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"Error: Image not found: {image_path}", file=sys.stderr)
        return 1
    ken_burns = {"type": args.effect}
    if args.effect == "zoom_in":
        ken_burns["from_scale"], ken_burns["to_scale"] = 1.0, 1.15
    elif args.effect == "zoom_out":
        ken_burns["from_scale"], ken_burns["to_scale"] = 1.15, 1.0
    elif args.effect.startswith("pan_"):
        ken_burns["distance_pct"] = 0.10
    # static: 无额外参数
    try:
        out = render_ken_burns_to_file(image_path, args.duration, ken_burns, args.out)
        print(f"Wrote: {out}", file=sys.stderr)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


def cmd_make(args: argparse.Namespace) -> int:
    """一条命令：音频 + 图片目录 → 图片驱动分段 → MP4，无需逐字稿与 API Key。"""
    import tempfile
    from .pipeline_s2 import run_image_driven_pipeline
    from .render_edl import render_edl_to_mp4

    audio_path = Path(args.audio)
    images_dir = Path(args.images)
    out_path = Path(args.out)
    if not audio_path.exists():
        print(f"Error: Audio not found: {audio_path}", file=sys.stderr)
        return 1
    if not images_dir.is_dir():
        print(f"Error: Image folder not found: {images_dir}", file=sys.stderr)
        return 1
    if not out_path.suffix:
        out_path = out_path.with_suffix(".mp4")

    try:
        with tempfile.TemporaryDirectory(prefix="autocut_make_") as tmp:
            tmp = Path(tmp)
            edl_path = tmp / "edl.json"
            print("Step 1/2: 图片驱动分段（Whisper + 文本对齐）...", file=sys.stderr)
            run_image_driven_pipeline(
                audio_path, images_dir,
                output_edl_path=edl_path,
                whisper_model=args.whisper,
                match_threshold=max(0.3, min(0.8, getattr(args, "match_threshold", 0.5))),
            )
            print("Step 2/2: 渲染视频...", file=sys.stderr)
            render_edl_to_mp4(
                edl_path, audio_path, out_path,
                image_folder=images_dir,
                resolution=getattr(args, "resolution", None),
                fps=getattr(args, "fps", 30),
                output_format=getattr(args, "output_format", "mp4"),
                audio_codec=getattr(args, "audio_codec", "aac"),
            )
        print(f"Done. Output: {out_path.resolve()}", file=sys.stderr)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
