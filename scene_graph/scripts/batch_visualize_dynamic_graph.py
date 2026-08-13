"""CLI for batch rendering dynamic graph object overlays from YAML config."""

from __future__ import annotations

import argparse
from pathlib import Path

from scene_graph.modules.config.dynamic_overlay_config import DynamicOverlayConfig
from scene_graph.modules.pipeline.dynamic_overlay_batch import (
    BatchItemResult,
    DynamicOverlayBatchProcessor,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render all matching video/dynamic-graph pairs in a dataset."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/dynamic_overlay.yaml"),
        help="YAML configuration path.",
    )
    return parser


def print_result(result: BatchItemResult) -> None:
    graph_text = f" | graph={result.graph_path.name}" if result.graph_path else ""
    output_text = f" | output={result.output_path}" if result.output_path else ""
    frame_text = (
        f" | frames={result.frame_output_dir}" if result.frame_output_dir else ""
    )
    print(
        f"[{result.status.value.upper():7}] {result.video_path.name}"
        f"{graph_text}{output_text}{frame_text} | {result.message}"
    )


def main() -> None:
    args = build_parser().parse_args()
    config = DynamicOverlayConfig.from_yaml(args.config)
    processor = DynamicOverlayBatchProcessor(
        config=config.batch,
        style=config.style,
        video_options=config.video,
        progress_callback=print_result,
    )
    summary = processor.run()
    print("\nBatch completed")
    print(f"Created: {summary.created_count}")
    print(f"Skipped: {summary.skipped_count}")
    print(f"Failed:  {summary.failed_count}")
    print(f"Video output: {config.batch.output_dir}")
    if config.video.export_frames:
        frame_root = config.batch.frame_output_root or config.batch.output_dir / "frames"
        print(f"Frame output: {frame_root}")


if __name__ == "__main__":
    main()
