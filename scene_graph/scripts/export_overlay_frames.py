"""CLI for exporting one object-overlaid image per source-video frame."""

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
        description=(
            "Draw dynamic scene-graph objects on every source-video frame and "
            "export the resulting images at the graph/original resolution."
        )
    )
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--graph", required=True, type=Path)
    parser.add_argument("--frame-output-dir", required=True, type=Path)
    parser.add_argument(
        "--output-video",
        type=Path,
        help="Optional MP4 output. Omit this argument for frame images only.",
    )
    parser.add_argument(
        "--interpolation",
        choices=("nearest", "interpolate", "track"),
        default="track",
    )
    parser.add_argument(
        "--resolution-mode",
        choices=("graph", "video", "strict"),
        default="graph",
        help=(
            "graph: output graph metadata size; video: preserve video size; "
            "strict: require both sizes to match."
        ),
    )
    parser.add_argument("--categories", help="Comma-separated category allow-list.")
    parser.add_argument(
        "--exclude-categories",
        help="Comma-separated category deny-list.",
    )
    parser.add_argument("--object-ids", help="Comma-separated object-ID allow-list.")
    parser.add_argument(
        "--label-mode",
        choices=("id", "label", "both"),
        default="label",
    )
    parser.add_argument("--show-confidence", action="store_true")
    parser.add_argument("--box-thickness", type=int, default=1)
    parser.add_argument("--font-scale", type=float, default=0.46)
    parser.add_argument("--image-extension", default=".png")
    parser.add_argument("--frame-name-prefix", default="frame_")
    parser.add_argument("--frame-index-digits", type=int, default=6)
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
        export_frames=True,
        frame_output_dir=args.frame_output_dir,
        frame_image_extension=args.image_extension,
        frame_name_prefix=args.frame_name_prefix,
        frame_index_digits=args.frame_index_digits,
        tracking_annotation_blend_weight=args.tracking_annotation_blend_weight,
        tracking_max_corners=args.tracking_max_corners,
        tracking_quality_level=args.tracking_quality_level,
        tracking_min_distance=args.tracking_min_distance,
        tracking_block_size=args.tracking_block_size,
        tracking_min_tracked_points=args.tracking_min_tracked_points,
        tracking_win_size=args.tracking_win_size,
        tracking_max_level=args.tracking_max_level,
    )

    visualizer = DynamicGraphVideoVisualizer.from_json(
        args.graph,
        renderer=ObjectOverlayRenderer(style),
        options=options,
    )

    if args.output_video is None:
        result = visualizer.export_frames(args.video, args.frame_output_dir)
        print(f"Created frame images: {result}")
    else:
        result = visualizer.render(args.video, args.output_video)
        print(f"Created overlay video: {result}")
        print(f"Created frame images: {args.frame_output_dir}")


if __name__ == "__main__":
    main()
