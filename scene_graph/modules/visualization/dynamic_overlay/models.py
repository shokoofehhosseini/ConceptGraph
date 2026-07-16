"""Domain models for timestamped dynamic scene-graph annotations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Axis-aligned bounding box in ``[x1, y1, x2, y2]`` coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError(
                "Invalid xyxy bounding box: "
                f"({self.x1}, {self.y1}, {self.x2}, {self.y2})."
            )

    @classmethod
    def from_xyxy(cls, values: Sequence[float]) -> "BoundingBox":
        if len(values) != 4:
            raise ValueError(f"Expected four bbox values, received {values!r}.")
        return cls(*map(float, values))

    def interpolate(self, other: "BoundingBox", alpha: float) -> "BoundingBox":
        weight = min(max(float(alpha), 0.0), 1.0)
        return BoundingBox(
            x1=self.x1 + (other.x1 - self.x1) * weight,
            y1=self.y1 + (other.y1 - self.y1) * weight,
            x2=self.x2 + (other.x2 - self.x2) * weight,
            y2=self.y2 + (other.y2 - self.y2) * weight,
        )

    def scale(self, x_scale: float, y_scale: float) -> "BoundingBox":
        return BoundingBox(
            x1=self.x1 * x_scale,
            y1=self.y1 * y_scale,
            x2=self.x2 * x_scale,
            y2=self.y2 * y_scale,
        )

    def clipped(self, width: int, height: int) -> "BoundingBox":
        max_x = max(width - 1, 0)
        max_y = max(height - 1, 0)
        return BoundingBox(
            x1=min(max(self.x1, 0.0), max_x),
            y1=min(max(self.y1, 0.0), max_y),
            x2=min(max(self.x2, 0.0), max_x),
            y2=min(max(self.y2, 0.0), max_y),
        )

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def as_int_xyxy(self) -> tuple[int, int, int, int]:
        return tuple(round(value) for value in (self.x1, self.y1, self.x2, self.y2))


@dataclass(frozen=True, slots=True)
class SceneObject:
    object_id: str
    label: str
    category: str
    bbox: BoundingBox
    confidence: float = 1.0
    visible: bool = True
    attributes: tuple[Any, ...] = ()

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "SceneObject":
        object_id = str(value["object_id"])
        return cls(
            object_id=object_id,
            label=str(value.get("label", object_id)),
            category=str(value.get("category", "unknown")),
            bbox=BoundingBox.from_xyxy(value["bbox"]),
            confidence=float(value.get("confidence", 1.0)),
            visible=bool(value.get("visible", True)),
            attributes=tuple(value.get("attributes", ())),
        )

    def interpolate(self, other: "SceneObject", alpha: float) -> "SceneObject":
        if self.object_id != other.object_id:
            raise ValueError("Only objects with matching IDs can be interpolated.")
        weight = min(max(float(alpha), 0.0), 1.0)
        nearest = self if weight < 0.5 else other
        return replace(
            nearest,
            bbox=self.bbox.interpolate(other.bbox, weight),
            confidence=(
                self.confidence
                + (other.confidence - self.confidence) * weight
            ),
            visible=self.visible and other.visible,
        )


@dataclass(frozen=True, slots=True)
class AnnotationFrame:
    frame_id: str
    frame_index: int
    time_sec: float
    objects: tuple[SceneObject, ...]
    relations: tuple[Mapping[str, Any], ...] = ()

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "AnnotationFrame":
        return cls(
            frame_id=str(value.get("frame_id", "")),
            frame_index=int(value.get("frame_index", 0)),
            time_sec=float(value["time_sec"]),
            objects=tuple(
                SceneObject.from_mapping(item) for item in value.get("objects", ())
            ),
            relations=tuple(value.get("relations", ())),
        )

    @property
    def visible_objects(self) -> tuple[SceneObject, ...]:
        return tuple(obj for obj in self.objects if obj.visible)


@dataclass(frozen=True, slots=True)
class ObjectCatalogEntry:
    object_id: str
    label: str
    category: str
    description: str = ""

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ObjectCatalogEntry":
        object_id = str(value["object_id"])
        return cls(
            object_id=object_id,
            label=str(value.get("label", object_id)),
            category=str(value.get("category", "unknown")),
            description=str(value.get("description", "")),
        )
