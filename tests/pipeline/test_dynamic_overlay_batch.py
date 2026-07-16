from __future__ import annotations

from pathlib import Path

from scene_graph.modules.config.dynamic_overlay_config import BatchVisualizationConfig
from scene_graph.modules.pipeline.dynamic_overlay_batch import DynamicOverlayBatchProcessor


def test_job_discovery_matches_filename(tmp_path: Path) -> None:
    video_dir = tmp_path / "videos"
    graph_dir = tmp_path / "graphs"
    output_dir = tmp_path / "outputs"
    video_dir.mkdir()
    graph_dir.mkdir()

    video = video_dir / "sample.mp4"
    graph = graph_dir / "sample_dynamic_graph.json"
    video.touch()
    graph.write_text("{}", encoding="utf-8")

    processor = DynamicOverlayBatchProcessor(
        BatchVisualizationConfig(video_dir, graph_dir, output_dir)
    )
    processor.validate_directories()
    job = processor.create_job(video)

    assert job is not None
    assert job.graph_path == graph
    assert job.output_path == output_dir / "sample_object_overlay.mp4"


def test_missing_graph_returns_no_job(tmp_path: Path) -> None:
    video_dir = tmp_path / "videos"
    graph_dir = tmp_path / "graphs"
    output_dir = tmp_path / "outputs"
    video_dir.mkdir()
    graph_dir.mkdir()
    video = video_dir / "sample.mp4"
    video.touch()

    processor = DynamicOverlayBatchProcessor(
        BatchVisualizationConfig(video_dir, graph_dir, output_dir)
    )
    assert processor.create_job(video) is None
