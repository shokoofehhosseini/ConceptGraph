"""CLI for rendering one dynamic scene graph over one video."""

from __future__ import annotations

import argparse
from pathlib import Path

from scene_graph.modules.config.dynamic_overlay_config import (
    OverlayStyle,
    VideoVisualizationOptions,
)
from scene_graph.modules.visualization.dynamic_overlay import (
    DynamicGraphVideoVisualizer,
    ObjectOverlayRenderer,
)


def _csv_set(value: str | None) -> frozenset[str] | None:
    if value is None:
        return None
    result = frozenset(item.strip() for item in value.split(",") if item.strip())
    return result or None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Draw dynamic-scene-graph object boxes on one video."
    )
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--graph", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--interpolation",
        choices=("nearest", "interpolate", "track"),
        default="track",
    )
    parser.add_argument(
        "--resolution-mode",
        choices=("graph", "video", "strict"),
        default="graph",
    )
    parser.add_argument("--frame-output-dir", type=Path)
    parser.add_argument("--image-extension", default=".png")
    parser.add_argument("--categories", help="Comma-separated category allow-list.")
    parser.add_argument("--exclude-categories", help="Comma-separated category deny-list.")
    parser.add_argument("--object-ids", help="Comma-separated object-ID allow-list.")
    parser.add_argument(
        "--label-mode",
        choices=("id", "label", "both"),
        default="label",
    )
    parser.add_argument("--show-confidence", action="store_true")
    parser.add_argument("--box-thickness", type=int, default=1)
    parser.add_argument("--font-scale", type=float, default=0.46)
    parser.add_argument("--start-sec", type=float)
    parser.add_argument("--end-sec", type=float)
    parser.add_argument("--codec", default="mp4v")
    parser.add_argument("--preserve-audio", action="store_true")
    parser.add_argument("--tracking-annotation-blend-weight", type=float, default=0.15)
    parser.add_argument("--tracking-max-corners", type=int, default=40)
    parser.add_argument("--tracking-quality-level", type=float, default=0.01)
    parser.add_argument("--tracking-min-distance", type=float, default=4.0)
    parser.add_argument("--tracking-block-size", type=int, default=7)
    parser.add_argument("--tracking-min-tracked-points", type=int, default=6)
    parser.add_argument("--tracking-win-size", type=int, default=21)
    parser.add_argument("--tracking-max-level", type=int, default=3)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    style = OverlayStyle(
        label_mode=args.label_mode,
        show_confidence=args.show_confidence,
        box_thickness=args.box_thickness,
        font_scale=args.font_scale,
    )
    options = VideoVisualizationOptions(
        interpolation=args.interpolation,
        include_categories=_csv_set(args.categories),
        exclude_categories=_csv_set(args.exclude_categories) or frozenset(),
        include_object_ids=_csv_set(args.object_ids),
        start_sec=args.start_sec,
        end_sec=args.end_sec,
        codec=args.codec,
        preserve_audio=args.preserve_audio,
        resolution_mode=args.resolution_mode,
        export_frames=args.frame_output_dir is not None,
        frame_output_dir=args.frame_output_dir,
        frame_image_extension=args.image_extension,
        tracking_annotation_blend_weight=args.tracking_annotation_blend_weight,
        tracking_max_corners=args.tracking_max_corners,
        tracking_quality_level=args.tracking_quality_level,
        tracking_min_distance=args.tracking_min_distance,
        tracking_block_size=args.tracking_block_size,
        tracking_min_tracked_points=args.tracking_min_tracked_points,
        tracking_win_size=args.tracking_win_size,
        tracking_max_level=args.tracking_max_level,
    )
    renderer = ObjectOverlayRenderer(style)
    visualizer = DynamicGraphVideoVisualizer.from_json(
        args.graph,
        renderer=renderer,
        options=options,
    )
    result = visualizer.render(args.video, args.output)
    print(f"Created: {result}")
    print(f"Size: {result.stat().st_size / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
    main()
