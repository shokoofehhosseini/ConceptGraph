"""Batch orchestration for matching videos with dynamic graph JSON files."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable

from ..config.dynamic_overlay_config import (
    BatchVisualizationConfig,
    OverlayStyle,
    VideoVisualizationOptions,
)
from ..visualization.dynamic_overlay.renderer import ObjectOverlayRenderer
from ..visualization.dynamic_overlay.video_visualizer import DynamicGraphVideoVisualizer


class BatchItemStatus(str, Enum):
    CREATED = "created"
    SKIPPED = "skipped"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class VisualizationJob:
    video_path: Path
    graph_path: Path
    output_path: Path


@dataclass(frozen=True, slots=True)
class BatchItemResult:
    video_path: Path
    status: BatchItemStatus
    graph_path: Path | None = None
    output_path: Path | None = None
    message: str = ""


@dataclass(frozen=True, slots=True)
class BatchSummary:
    results: tuple[BatchItemResult, ...]

    @property
    def created_count(self) -> int:
        return sum(item.status is BatchItemStatus.CREATED for item in self.results)

    @property
    def skipped_count(self) -> int:
        return sum(item.status is BatchItemStatus.SKIPPED for item in self.results)

    @property
    def failed_count(self) -> int:
        return sum(item.status is BatchItemStatus.FAILED for item in self.results)


ProgressCallback = Callable[[BatchItemResult], None]


class DynamicOverlayBatchProcessor:
    """Discover matching video/JSON pairs and render each pair independently."""

    def __init__(
        self,
        config: BatchVisualizationConfig,
        style: OverlayStyle | None = None,
        video_options: VideoVisualizationOptions | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        self.config = config
        self.style = style or OverlayStyle()
        self.video_options = video_options or VideoVisualizationOptions()
        self.progress_callback = progress_callback
        self.renderer = ObjectOverlayRenderer(self.style)

    def validate_directories(self) -> None:
        if not self.config.video_dir.is_dir():
            raise NotADirectoryError(f"Video directory does not exist: {self.config.video_dir}")
        if not self.config.graph_dir.is_dir():
            raise NotADirectoryError(f"Graph directory does not exist: {self.config.graph_dir}")
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

    def discover_videos(self) -> tuple[Path, ...]:
        pattern = f"*{self.config.video_extension}"
        iterator = (
            self.config.video_dir.rglob(pattern)
            if self.config.recursive
            else self.config.video_dir.glob(pattern)
        )
        return tuple(sorted(path for path in iterator if path.is_file()))

    def create_job(self, video_path: Path) -> VisualizationJob | None:
        relative_parent = video_path.relative_to(self.config.video_dir).parent
        graph_name = f"{video_path.stem}{self.config.graph_suffix}"

        # Prefer a mirrored graph directory when recursive input is used, then
        # fall back to a flat graph directory for existing datasets.
        graph_candidates = (
            self.config.graph_dir / relative_parent / graph_name,
            self.config.graph_dir / graph_name,
        )
        graph_path = next((path for path in graph_candidates if path.is_file()), None)
        if graph_path is None:
            return None

        output_parent = self.config.output_dir / relative_parent
        output_path = output_parent / f"{video_path.stem}{self.config.output_suffix}"
        return VisualizationJob(video_path, graph_path, output_path)

    def run(self) -> BatchSummary:
        self.validate_directories()
        results: list[BatchItemResult] = []

        for video_path in self.discover_videos():
            job = self.create_job(video_path)
            if job is None:
                result = BatchItemResult(
                    video_path=video_path,
                    status=BatchItemStatus.SKIPPED,
                    message=(
                        "Matching graph not found: "
                        f"{video_path.stem}{self.config.graph_suffix}"
                    ),
                )
                self._record(results, result)
                continue

            if job.output_path.exists() and not self.config.overwrite:
                result = BatchItemResult(
                    video_path=job.video_path,
                    graph_path=job.graph_path,
                    output_path=job.output_path,
                    status=BatchItemStatus.SKIPPED,
                    message="Output already exists and overwrite=False.",
                )
                self._record(results, result)
                continue

            try:
                job.output_path.parent.mkdir(parents=True, exist_ok=True)
                visualizer = DynamicGraphVideoVisualizer.from_json(
                    job.graph_path,
                    renderer=self.renderer,
                    options=self.video_options,
                )
                output_path = visualizer.render(job.video_path, job.output_path)
                result = BatchItemResult(
                    video_path=job.video_path,
                    graph_path=job.graph_path,
                    output_path=output_path,
                    status=BatchItemStatus.CREATED,
                    message=f"{output_path.stat().st_size / (1024 * 1024):.2f} MB",
                )
                self._record(results, result)
            except Exception as error:
                job.output_path.unlink(missing_ok=True)
                result = BatchItemResult(
                    video_path=job.video_path,
                    graph_path=job.graph_path,
                    output_path=job.output_path,
                    status=BatchItemStatus.FAILED,
                    message=f"{type(error).__name__}: {error}",
                )
                self._record(results, result)
                if not self.config.continue_on_error:
                    raise

        return BatchSummary(tuple(results))

    def _record(
        self,
        results: list[BatchItemResult],
        result: BatchItemResult,
    ) -> None:
        results.append(result)
        if self.progress_callback is not None:
            self.progress_callback(result)
