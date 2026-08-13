"""Batch orchestration for matching videos with dynamic graph JSON files."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, replace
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
    frame_output_dir: Path | None = None


@dataclass(frozen=True, slots=True)
class BatchItemResult:
    video_path: Path
    status: BatchItemStatus
    graph_path: Path | None = None
    output_path: Path | None = None
    frame_output_dir: Path | None = None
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
            raise NotADirectoryError(
                f"Video directory does not exist: {self.config.video_dir}"
            )
        if not self.config.graph_dir.is_dir():
            raise NotADirectoryError(
                f"Graph directory does not exist: {self.config.graph_dir}"
            )
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        if self.video_options.export_frames:
            self._frame_output_root().mkdir(parents=True, exist_ok=True)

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

        graph_candidates = (
            self.config.graph_dir / relative_parent / graph_name,
            self.config.graph_dir / graph_name,
        )
        graph_path = next((path for path in graph_candidates if path.is_file()), None)
        if graph_path is None:
            return None

        output_parent = self.config.output_dir / relative_parent
        output_path = output_parent / f"{video_path.stem}{self.config.output_suffix}"

        frame_output_dir = None
        if self.video_options.export_frames:
            frame_output_dir = self._frame_output_root() / relative_parent / video_path.stem

        return VisualizationJob(
            video_path=video_path,
            graph_path=graph_path,
            output_path=output_path,
            frame_output_dir=frame_output_dir,
        )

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

            if self._job_is_complete(job) and not self.config.overwrite:
                result = BatchItemResult(
                    video_path=job.video_path,
                    graph_path=job.graph_path,
                    output_path=job.output_path,
                    frame_output_dir=job.frame_output_dir,
                    status=BatchItemStatus.SKIPPED,
                    message="Video and requested frame outputs already exist.",
                )
                self._record(results, result)
                continue

            try:
                self._prepare_job_outputs(job)
                job_options = replace(
                    self.video_options,
                    frame_output_dir=job.frame_output_dir,
                )
                visualizer = DynamicGraphVideoVisualizer.from_json(
                    job.graph_path,
                    renderer=self.renderer,
                    options=job_options,
                )
                output_path = visualizer.render(job.video_path, job.output_path)
                frame_message = ""
                if job.frame_output_dir is not None:
                    frame_count = self._count_exported_frames(job.frame_output_dir)
                    frame_message = f", {frame_count} frame images"
                result = BatchItemResult(
                    video_path=job.video_path,
                    graph_path=job.graph_path,
                    output_path=output_path,
                    frame_output_dir=job.frame_output_dir,
                    status=BatchItemStatus.CREATED,
                    message=(
                        f"{output_path.stat().st_size / (1024 * 1024):.2f} MB"
                        f"{frame_message}"
                    ),
                )
                self._record(results, result)
            except Exception as error:
                job.output_path.unlink(missing_ok=True)
                result = BatchItemResult(
                    video_path=job.video_path,
                    graph_path=job.graph_path,
                    output_path=job.output_path,
                    frame_output_dir=job.frame_output_dir,
                    status=BatchItemStatus.FAILED,
                    message=f"{type(error).__name__}: {error}",
                )
                self._record(results, result)
                if not self.config.continue_on_error:
                    raise

        return BatchSummary(tuple(results))

    def _frame_output_root(self) -> Path:
        return self.config.frame_output_root or self.config.output_dir / "frames"

    def _job_is_complete(self, job: VisualizationJob) -> bool:
        if not job.output_path.is_file():
            return False
        if job.frame_output_dir is None:
            return True
        return self._count_exported_frames(job.frame_output_dir) > 0

    def _prepare_job_outputs(self, job: VisualizationJob) -> None:
        job.output_path.parent.mkdir(parents=True, exist_ok=True)
        if self.config.overwrite:
            job.output_path.unlink(missing_ok=True)
            if job.frame_output_dir is not None and job.frame_output_dir.exists():
                shutil.rmtree(job.frame_output_dir)
        if job.frame_output_dir is not None:
            job.frame_output_dir.mkdir(parents=True, exist_ok=True)

    def _count_exported_frames(self, frame_dir: Path) -> int:
        extension = self.video_options.frame_image_extension
        return sum(1 for path in frame_dir.glob(f"*{extension}") if path.is_file())

    def _record(
        self,
        results: list[BatchItemResult],
        result: BatchItemResult,
    ) -> None:
        results.append(result)
        if self.progress_callback is not None:
            self.progress_callback(result)
