"""Single-video orchestration for dynamic scene-graph object overlays."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from ...config.dynamic_overlay_config import VideoVisualizationOptions
from .graph import DynamicSceneGraph
from .interpolation import FrameSampler, build_frame_sampler
from .models import SceneObject
from .renderer import ObjectOverlayRenderer


class DynamicGraphVideoVisualizer:
    """Draw graph objects on every decoded source-video frame.

    The output coordinate system is controlled by ``resolution_mode``:

    - ``graph``: resize every source frame to the graph metadata resolution.
    - ``video``: keep the source-video resolution and scale graph coordinates.
    - ``strict``: require both resolutions to match exactly.
    """

    def __init__(
        self,
        graph: DynamicSceneGraph,
        renderer: ObjectOverlayRenderer | None = None,
        options: VideoVisualizationOptions | None = None,
        sampler: FrameSampler | None = None,
    ) -> None:
        self.graph = graph
        self.renderer = renderer or ObjectOverlayRenderer()
        self.options = options or VideoVisualizationOptions()
        self.sampler = sampler or build_frame_sampler(
            self.options.interpolation,
            self.options,
        )

    @classmethod
    def from_json(
        cls,
        json_path: str | Path,
        renderer: ObjectOverlayRenderer | None = None,
        options: VideoVisualizationOptions | None = None,
        sampler: FrameSampler | None = None,
    ) -> "DynamicGraphVideoVisualizer":
        return cls(
            graph=DynamicSceneGraph.from_json(json_path),
            renderer=renderer,
            options=options,
            sampler=sampler,
        )

    def render(self, video_path: str | Path, output_path: str | Path) -> Path:
        """Create an overlay MP4 and optionally export every overlaid frame."""

        source = self._validate_source(video_path)
        destination = Path(output_path)
        if source.resolve() == destination.resolve():
            raise ValueError("Input and output video paths must be different.")
        destination.parent.mkdir(parents=True, exist_ok=True)

        if self.options.export_frames and self.options.frame_output_dir is None:
            raise ValueError(
                "export_frames=True requires frame_output_dir for single-video rendering."
            )
        frame_output_dir = (
            self.options.frame_output_dir if self.options.export_frames else None
        )

        self._reset_sampler()
        if self.options.preserve_audio:
            with tempfile.TemporaryDirectory(prefix="conceptgraph_overlay_") as temp_dir:
                silent_path = Path(temp_dir) / "overlay_silent.mp4"
                self._process_video(
                    source,
                    output_video_path=silent_path,
                    frame_output_dir=frame_output_dir,
                )
                self._mux_audio(source, silent_path, destination)
        else:
            self._process_video(
                source,
                output_video_path=destination,
                frame_output_dir=frame_output_dir,
            )
        return destination

    def export_frames(
        self,
        video_path: str | Path,
        output_dir: str | Path,
    ) -> Path:
        """Export one overlaid image for every selected source-video frame."""

        source = self._validate_source(video_path)
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        self._reset_sampler()
        self._process_video(
            source,
            output_video_path=None,
            frame_output_dir=destination,
        )
        return destination

    def _process_video(
        self,
        video_path: Path,
        *,
        output_video_path: Path | None,
        frame_output_dir: Path | None,
    ) -> None:
        if output_video_path is None and frame_output_dir is None:
            raise ValueError("At least one video or frame output must be requested.")

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"OpenCV could not open video: {video_path}")

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or source_width <= 0 or source_height <= 0:
            capture.release()
            raise RuntimeError("The input video has invalid FPS or frame dimensions.")

        output_size = self._resolve_output_size(source_width, source_height)
        writer = self._create_writer(output_video_path, fps, output_size)

        if frame_output_dir is not None:
            frame_output_dir.mkdir(parents=True, exist_ok=True)

        source_frame_index = 0
        processed_frames = 0
        try:
            while True:
                ok, source_frame = capture.read()
                if not ok:
                    break

                time_sec = source_frame_index / fps
                current_index = source_frame_index
                source_frame_index += 1

                if (
                    self.options.start_sec is not None
                    and time_sec < self.options.start_sec
                ):
                    continue
                if self.options.end_sec is not None and time_sec > self.options.end_sec:
                    break

                frame_bgr = self._prepare_frame(source_frame, output_size)
                objects = self.sampler.objects_at(
                    self.graph,
                    time_sec,
                    frame_bgr=frame_bgr,
                    frame_index=current_index,
                )
                selected = self._filter_objects(objects)
                overlay = self.renderer.draw(
                    frame_bgr,
                    selected,
                    annotation_size=self.graph.annotation_size,
                )

                if writer is not None:
                    writer.write(overlay)
                if frame_output_dir is not None:
                    self._write_frame(frame_output_dir, current_index, overlay)
                processed_frames += 1
        finally:
            capture.release()
            if writer is not None:
                writer.release()

        if processed_frames == 0:
            if output_video_path is not None:
                output_video_path.unlink(missing_ok=True)
            raise RuntimeError(
                "No frames were processed. Check start_sec/end_sec and input video."
            )

    def _resolve_output_size(
        self,
        source_width: int,
        source_height: int,
    ) -> tuple[int, int]:
        graph_width, graph_height = self.graph.annotation_size
        source_size = (source_width, source_height)
        graph_size = (graph_width, graph_height)

        if self.options.resolution_mode == "graph":
            return graph_size
        if self.options.resolution_mode == "video":
            return source_size
        if source_size != graph_size:
            raise ValueError(
                "Video and graph resolutions differ in strict mode: "
                f"video={source_width}x{source_height}, "
                f"graph={graph_width}x{graph_height}."
            )
        return source_size

    def _prepare_frame(
        self,
        frame_bgr: np.ndarray,
        output_size: tuple[int, int],
    ) -> np.ndarray:
        output_width, output_height = output_size
        frame_height, frame_width = frame_bgr.shape[:2]
        if (frame_width, frame_height) == output_size:
            return frame_bgr
        return cv2.resize(
            frame_bgr,
            (output_width, output_height),
            interpolation=cv2.INTER_LINEAR,
        )

    def _create_writer(
        self,
        output_path: Path | None,
        fps: float,
        output_size: tuple[int, int],
    ) -> cv2.VideoWriter | None:
        if output_path is None:
            return None
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*self.options.codec),
            fps,
            output_size,
        )
        if not writer.isOpened():
            raise RuntimeError(
                f"OpenCV could not create {output_path} "
                f"with codec {self.options.codec!r}."
            )
        return writer

    def _write_frame(
        self,
        output_dir: Path,
        frame_index: int,
        frame_bgr: np.ndarray,
    ) -> None:
        filename = (
            f"{self.options.frame_name_prefix}"
            f"{frame_index:0{self.options.frame_index_digits}d}"
            f"{self.options.frame_image_extension}"
        )
        frame_path = output_dir / filename
        if not cv2.imwrite(str(frame_path), frame_bgr):
            raise RuntimeError(f"OpenCV could not write frame image: {frame_path}")

    def _filter_objects(
        self,
        objects: Iterable[SceneObject],
    ) -> tuple[SceneObject, ...]:
        selected: list[SceneObject] = []
        for obj in objects:
            if (
                self.options.include_categories is not None
                and obj.category not in self.options.include_categories
            ):
                continue
            if obj.category in self.options.exclude_categories:
                continue
            if (
                self.options.include_object_ids is not None
                and obj.object_id not in self.options.include_object_ids
            ):
                continue
            selected.append(obj)
        return tuple(selected)

    def _reset_sampler(self) -> None:
        reset = getattr(self.sampler, "reset", None)
        if callable(reset):
            reset()

    @staticmethod
    def _validate_source(video_path: str | Path) -> Path:
        source = Path(video_path)
        if not source.is_file():
            raise FileNotFoundError(f"Video not found: {source}")
        return source

    @staticmethod
    def _mux_audio(
        original_video: Path,
        silent_video: Path,
        output_path: Path,
    ) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError(
                "preserve_audio=True requires ffmpeg on PATH. "
                "Set preserve_audio=False when audio is not needed."
            )
        command = [
            ffmpeg,
            "-y",
            "-i",
            str(silent_video),
            "-i",
            str(original_video),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            str(output_path),
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed to preserve audio:\n{result.stderr}")
