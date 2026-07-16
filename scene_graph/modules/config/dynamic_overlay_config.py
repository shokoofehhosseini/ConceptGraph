"""Typed configuration for dynamic scene-graph object overlays."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping

InterpolationMode = Literal["nearest", "interpolate"]
LabelMode = Literal["id", "label", "both"]


def _optional_string_set(value: Any) -> frozenset[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        items = (item.strip() for item in value.split(","))
    else:
        items = (str(item).strip() for item in value)
    result = frozenset(item for item in items if item)
    return result or None


def _string_set(value: Any) -> frozenset[str]:
    return _optional_string_set(value) or frozenset()


@dataclass(frozen=True, slots=True)
class OverlayStyle:
    """Visual styling used when drawing object annotations."""

    label_mode: LabelMode = "label"
    show_confidence: bool = False
    box_thickness: int = 1
    font_scale: float = 0.46
    text_thickness: int = 1
    label_padding: int = 4

    def __post_init__(self) -> None:
        if self.label_mode not in {"id", "label", "both"}:
            raise ValueError(f"Unsupported label mode: {self.label_mode!r}.")
        if self.box_thickness <= 0:
            raise ValueError("box_thickness must be positive.")
        if self.font_scale <= 0:
            raise ValueError("font_scale must be positive.")
        if self.text_thickness <= 0:
            raise ValueError("text_thickness must be positive.")
        if self.label_padding < 0:
            raise ValueError("label_padding cannot be negative.")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> "OverlayStyle":
        data = dict(value or {})
        return cls(
            label_mode=str(data.get("label_mode", "label")),  # type: ignore[arg-type]
            show_confidence=bool(data.get("show_confidence", False)),
            box_thickness=int(data.get("box_thickness", 1)),
            font_scale=float(data.get("font_scale", 0.46)),
            text_thickness=int(data.get("text_thickness", 1)),
            label_padding=int(data.get("label_padding", 4)),
        )


@dataclass(frozen=True, slots=True)
class VideoVisualizationOptions:
    """Options controlling timestamp sampling, filtering, and video output."""

    interpolation: InterpolationMode = "interpolate"
    include_categories: frozenset[str] | None = None
    exclude_categories: frozenset[str] = field(default_factory=frozenset)
    include_object_ids: frozenset[str] | None = None
    start_sec: float | None = None
    end_sec: float | None = None
    codec: str = "mp4v"
    preserve_audio: bool = False

    def __post_init__(self) -> None:
        if self.interpolation not in {"nearest", "interpolate"}:
            raise ValueError(f"Unsupported interpolation mode: {self.interpolation!r}.")
        if len(self.codec) != 4:
            raise ValueError("codec must contain exactly four characters.")
        if self.start_sec is not None and self.start_sec < 0:
            raise ValueError("start_sec cannot be negative.")
        if self.end_sec is not None and self.end_sec < 0:
            raise ValueError("end_sec cannot be negative.")
        if (
            self.start_sec is not None
            and self.end_sec is not None
            and self.end_sec < self.start_sec
        ):
            raise ValueError("end_sec cannot be earlier than start_sec.")

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any] | None,
    ) -> "VideoVisualizationOptions":
        data = dict(value or {})
        return cls(
            interpolation=str(data.get("interpolation", "interpolate")),  # type: ignore[arg-type]
            include_categories=_optional_string_set(data.get("include_categories")),
            exclude_categories=_string_set(data.get("exclude_categories")),
            include_object_ids=_optional_string_set(data.get("include_object_ids")),
            start_sec=(
                None if data.get("start_sec") is None else float(data["start_sec"])
            ),
            end_sec=None if data.get("end_sec") is None else float(data["end_sec"]),
            codec=str(data.get("codec", "mp4v")),
            preserve_audio=bool(data.get("preserve_audio", False)),
        )


@dataclass(frozen=True, slots=True)
class BatchVisualizationConfig:
    """Paths, filename rules, and execution behavior for batch rendering."""

    video_dir: Path
    graph_dir: Path
    output_dir: Path
    video_extension: str = ".mp4"
    graph_suffix: str = "_dynamic_graph.json"
    output_suffix: str = "_object_overlay.mp4"
    recursive: bool = False
    overwrite: bool = False
    continue_on_error: bool = True

    def __post_init__(self) -> None:
        if not self.video_extension.startswith("."):
            raise ValueError("video_extension must start with '.'.")
        if not self.graph_suffix.endswith(".json"):
            raise ValueError("graph_suffix must end with '.json'.")
        if not self.output_suffix.lower().endswith(".mp4"):
            raise ValueError("output_suffix must end with '.mp4'.")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "BatchVisualizationConfig":
        data = dict(value)
        required = ("video_dir", "graph_dir", "output_dir")
        missing = [name for name in required if not data.get(name)]
        if missing:
            raise ValueError("Missing required batch path(s): " + ", ".join(sorted(missing)))
        return cls(
            video_dir=Path(str(data["video_dir"])).expanduser(),
            graph_dir=Path(str(data["graph_dir"])).expanduser(),
            output_dir=Path(str(data["output_dir"])).expanduser(),
            video_extension=str(data.get("video_extension", ".mp4")),
            graph_suffix=str(data.get("graph_suffix", "_dynamic_graph.json")),
            output_suffix=str(data.get("output_suffix", "_object_overlay.mp4")),
            recursive=bool(data.get("recursive", False)),
            overwrite=bool(data.get("overwrite", False)),
            continue_on_error=bool(data.get("continue_on_error", True)),
        )


@dataclass(frozen=True, slots=True)
class DynamicOverlayConfig:
    """Complete application configuration loaded from a YAML file."""

    batch: BatchVisualizationConfig
    style: OverlayStyle = field(default_factory=OverlayStyle)
    video: VideoVisualizationOptions = field(default_factory=VideoVisualizationOptions)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "DynamicOverlayConfig":
        paths = dict(value.get("paths", {}))
        matching = dict(value.get("matching", {}))
        batch_values = dict(value.get("batch", {}))
        merged_batch = {**paths, **matching, **batch_values}
        return cls(
            batch=BatchVisualizationConfig.from_mapping(merged_batch),
            style=OverlayStyle.from_mapping(value.get("overlay")),
            video=VideoVisualizationOptions.from_mapping(value.get("video")),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DynamicOverlayConfig":
        try:
            import yaml
        except ImportError as error:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "Reading YAML configuration requires PyYAML. "
                "Install it with: pip install PyYAML"
            ) from error

        config_path = Path(path)
        if not config_path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        with config_path.open("r", encoding="utf-8") as file:
            payload = yaml.safe_load(file) or {}
        if not isinstance(payload, Mapping):
            raise ValueError("The YAML root must be a mapping/object.")
        return cls.from_mapping(payload)
