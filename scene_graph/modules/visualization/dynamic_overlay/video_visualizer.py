"""Single-video orchestration for dynamic scene-graph object overlays."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable

import cv2

from ...config.dynamic_overlay_config import VideoVisualizationOptions
from .graph import DynamicSceneGraph
from .interpolation import FrameSampler, build_frame_sampler
from .models import SceneObject
from .renderer import ObjectOverlayRenderer


class DynamicGraphVideoVisualizer:
    """Read a video, sample graph annotations, and write an overlay video."""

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
        self.sampler = sampler or build_frame_sampler(self.options.interpolation)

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
        source = Path(video_path)
        destination = Path(output_path)
        if not source.is_file():
            raise FileNotFoundError(f"Video not found: {source}")
        if source.resolve() == destination.resolve():
            raise ValueError("Input and output video paths must be different.")
        destination.parent.mkdir(parents=True, exist_ok=True)

        # if self.options.preserve_audio:
        #     with tempfile.TemporaryDirectory(prefix="conceptgraph_overlay_") as temp_dir:
        #         silent_path = Path(temp_dir) / "overlay_silent.mp4"
        #         self._render_silent(source, silent_path)
        #         self._mux_audio(source, silent_path, destination)
        # else:
        self._render_silent(source, destination)
        return destination

    def _render_silent(self, video_path: Path, output_path: Path) -> None:
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"OpenCV could not open video: {video_path}")

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or width <= 0 or height <= 0:
            capture.release()
            raise RuntimeError("The input video has invalid FPS or frame dimensions.")

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*self.options.codec),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            capture.release()
            raise RuntimeError(
                f"OpenCV could not create {output_path} "
                f"with codec {self.options.codec!r}."
            )

        frame_number = 0
        written_frames = 0
        try:
            while True:
                ok, frame_bgr = capture.read()
                if not ok:
                    break

                time_sec = frame_number / fps
                frame_number += 1

                if self.options.start_sec is not None and time_sec < self.options.start_sec:
                    continue
                if self.options.end_sec is not None and time_sec > self.options.end_sec:
                    break

                objects = self.sampler.objects_at(self.graph, time_sec)
                selected = self._filter_objects(objects)
                overlay = self.renderer.draw(
                    frame_bgr,
                    selected,
                    annotation_size=self.graph.annotation_size,
                )
                writer.write(overlay)
                written_frames += 1
        finally:
            capture.release()
            writer.release()

        if written_frames == 0:
            output_path.unlink(missing_ok=True)
            raise RuntimeError(
                "No frames were written. Check the requested start_sec/end_sec range."
            )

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

    # @staticmethod
    # def _mux_audio(
    #     original_video: Path,
    #     silent_video: Path,
    #     output_path: Path,
    # ) -> None:
    #     ffmpeg = shutil.which("ffmpeg")
    #     if ffmpeg is None:
    #         raise RuntimeError(
    #             "preserve_audio=True requires ffmpeg on PATH. "
    #             "Set preserve_audio=False when audio is not needed."
    #         )
    #     command = [
    #         ffmpeg,
    #         "-y",
    #         "-i",
    #         str(silent_video),
    #         "-i",
    #         str(original_video),
    #         "-map",
    #         "0:v:0",
    #         "-map",
    #         "1:a?",
    #         "-c:v",
    #         "copy",
    #         "-c:a",
    #         "aac",
    #         "-shortest",
    #         str(output_path),
    #     ]
    #     result = subprocess.run(command, capture_output=True, text=True, check=False)
    #     if result.returncode != 0:
    #         raise RuntimeError(f"ffmpeg failed to preserve audio:\n{result.stderr}")
