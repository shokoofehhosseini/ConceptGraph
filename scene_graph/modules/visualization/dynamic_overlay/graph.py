"""Loading and timestamp indexing for dynamic scene-graph JSON files."""

from __future__ import annotations

import bisect
import json
from pathlib import Path
from typing import Any, Mapping

from .models import AnnotationFrame, ObjectCatalogEntry


class DynamicSceneGraph:
    """Validated ``dynamic_scene_graph_v1.0`` annotation sequence."""

    SUPPORTED_SCHEMA = "dynamic_scene_graph_v1.0"
    SUPPORTED_COORDINATE_FORMAT = "xyxy_pixel"

    def __init__(self, payload: Mapping[str, Any]) -> None:
        schema_version = str(payload.get("schema_version", ""))
        if schema_version != self.SUPPORTED_SCHEMA:
            raise ValueError(
                f"Unsupported schema {schema_version!r}; "
                f"expected {self.SUPPORTED_SCHEMA!r}."
            )

        metadata = dict(payload.get("metadata", {}))
        coordinate_format = str(metadata.get("coordinate_format", ""))
        if coordinate_format != self.SUPPORTED_COORDINATE_FORMAT:
            raise ValueError(
                f"Unsupported coordinate format {coordinate_format!r}; "
                f"expected {self.SUPPORTED_COORDINATE_FORMAT!r}."
            )
        width = int(metadata.get("width", 0))
        height = int(metadata.get("height", 0))
        if width <= 0 or height <= 0:
            raise ValueError("Graph metadata width and height must be positive.")

        frames = tuple(
            sorted(
                (
                    AnnotationFrame.from_mapping(frame)
                    for frame in payload.get("frames", ())
                ),
                key=lambda frame: frame.time_sec,
            )
        )
        if not frames:
            raise ValueError("The dynamic scene graph contains no annotated frames.")

        times = tuple(frame.time_sec for frame in frames)
        if len(set(times)) != len(times):
            raise ValueError("Annotated frame timestamps must be unique.")

        catalog = tuple(
            ObjectCatalogEntry.from_mapping(item)
            for item in payload.get("object_catalog", ())
        )

        self.schema_version = schema_version
        self.video_id = str(payload.get("video_id", ""))
        self.metadata = metadata
        self.frames = frames
        self.object_catalog = catalog
        self.temporal_relations = tuple(payload.get("temporal_relations", ()))
        self.notes = payload.get("notes")
        self._times = times
        self._catalog_by_id = {item.object_id: item for item in catalog}

    @classmethod
    def from_json(cls, json_path: str | Path) -> "DynamicSceneGraph":
        path = Path(json_path)
        if not path.is_file():
            raise FileNotFoundError(f"Dynamic graph JSON not found: {path}")
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if not isinstance(payload, Mapping):
            raise ValueError("The dynamic graph JSON root must be an object.")
        return cls(payload)

    @property
    def annotation_size(self) -> tuple[int, int]:
        return int(self.metadata["width"]), int(self.metadata["height"])

    @property
    def first_time_sec(self) -> float:
        return self.frames[0].time_sec

    @property
    def last_time_sec(self) -> float:
        return self.frames[-1].time_sec

    def catalog_entry(self, object_id: str) -> ObjectCatalogEntry | None:
        return self._catalog_by_id.get(object_id)

    def surrounding_frames(
        self,
        time_sec: float,
    ) -> tuple[AnnotationFrame, AnnotationFrame, float]:
        """Return previous frame, following frame, and normalized interval weight."""

        timestamp = float(time_sec)
        insertion = bisect.bisect_left(self._times, timestamp)
        if insertion <= 0:
            frame = self.frames[0]
            return frame, frame, 0.0
        if insertion >= len(self.frames):
            frame = self.frames[-1]
            return frame, frame, 0.0

        previous = self.frames[insertion - 1]
        following = self.frames[insertion]
        interval = following.time_sec - previous.time_sec
        alpha = 0.0 if interval <= 0 else (timestamp - previous.time_sec) / interval
        return previous, following, min(max(alpha, 0.0), 1.0)
