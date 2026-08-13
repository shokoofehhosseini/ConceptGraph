"""Typed configuration for dynamic scene-graph object overlays."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping

InterpolationMode = Literal["nearest", "interpolate", "track"]
LabelMode = Literal["id", "label", "both"]
ResolutionMode = Literal["graph", "video", "strict"]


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


def _optional_path(value: Any) -> Path | None:
    if value in (None, ""):
        return None
    return Path(str(value)).expanduser()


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
    """Options controlling sampling, tracking, frame export, and video output."""

    interpolation: InterpolationMode = "track"
    include_categories: frozenset[str] | None = None
    exclude_categories: frozenset[str] = field(default_factory=frozenset)
    include_object_ids: frozenset[str] | None = None
    start_sec: float | None = None
    end_sec: float | None = None
    codec: str = "mp4v"
    preserve_audio: bool = False

    # Resolution behavior:
    # - graph: resize source frames to metadata width/height before drawing.
    # - video: preserve source-video resolution and scale graph coordinates.
    # - strict: require source-video and graph resolutions to be identical.
    resolution_mode: ResolutionMode = "graph"

    # Optional one-image-per-frame export.
    export_frames: bool = False
    frame_output_dir: Path | None = None
    frame_image_extension: str = ".png"
    frame_name_prefix: str = "frame_"
    frame_index_digits: int = 6

    # Tracking parameters used only with interpolation="track".
    tracking_annotation_blend_weight: float = 0.15
    tracking_max_corners: int = 40
    tracking_quality_level: float = 0.01
    tracking_min_distance: float = 4.0
    tracking_block_size: int = 7
    tracking_min_tracked_points: int = 6
    tracking_win_size: int = 21
    tracking_max_level: int = 3

    def __post_init__(self) -> None:
        if self.interpolation not in {"nearest", "interpolate", "track"}:
            raise ValueError(f"Unsupported interpolation mode: {self.interpolation!r}.")
        if self.resolution_mode not in {"graph", "video", "strict"}:
            raise ValueError(f"Unsupported resolution mode: {self.resolution_mode!r}.")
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
        if not self.frame_image_extension.startswith("."):
            raise ValueError("frame_image_extension must start with '.'.")
        if self.frame_image_extension.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            raise ValueError("frame_image_extension must be PNG, JPEG, or WebP.")
        if not self.frame_name_prefix:
            raise ValueError("frame_name_prefix cannot be empty.")
        if self.frame_index_digits <= 0:
            raise ValueError("frame_index_digits must be positive.")
        if not 0.0 <= self.tracking_annotation_blend_weight <= 1.0:
            raise ValueError("tracking_annotation_blend_weight must be in [0, 1].")
        if self.tracking_max_corners <= 0:
            raise ValueError("tracking_max_corners must be positive.")
        if self.tracking_quality_level <= 0:
            raise ValueError("tracking_quality_level must be positive.")
        if self.tracking_min_distance < 0:
            raise ValueError("tracking_min_distance cannot be negative.")
        if self.tracking_block_size <= 0:
            raise ValueError("tracking_block_size must be positive.")
        if self.tracking_min_tracked_points <= 0:
            raise ValueError("tracking_min_tracked_points must be positive.")
        if self.tracking_win_size <= 0:
            raise ValueError("tracking_win_size must be positive.")
        if self.tracking_max_level < 0:
            raise ValueError("tracking_max_level cannot be negative.")

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any] | None,
    ) -> "VideoVisualizationOptions":
        data = dict(value or {})
        return cls(
            interpolation=str(data.get("interpolation", "track")),  # type: ignore[arg-type]
            include_categories=_optional_string_set(data.get("include_categories")),
            exclude_categories=_string_set(data.get("exclude_categories")),
            include_object_ids=_optional_string_set(data.get("include_object_ids")),
            start_sec=None if data.get("start_sec") is None else float(data["start_sec"]),
            end_sec=None if data.get("end_sec") is None else float(data["end_sec"]),
            codec=str(data.get("codec", "mp4v")),
            preserve_audio=bool(data.get("preserve_audio", False)),
            resolution_mode=str(data.get("resolution_mode", "graph")),  # type: ignore[arg-type]
            export_frames=bool(data.get("export_frames", False)),
            frame_output_dir=_optional_path(data.get("frame_output_dir")),
            frame_image_extension=str(data.get("frame_image_extension", ".png")),
            frame_name_prefix=str(data.get("frame_name_prefix", "frame_")),
            frame_index_digits=int(data.get("frame_index_digits", 6)),
            tracking_annotation_blend_weight=float(
                data.get("tracking_annotation_blend_weight", 0.15)
            ),
            tracking_max_corners=int(data.get("tracking_max_corners", 40)),
            tracking_quality_level=float(data.get("tracking_quality_level", 0.01)),
            tracking_min_distance=float(data.get("tracking_min_distance", 4.0)),
            tracking_block_size=int(data.get("tracking_block_size", 7)),
            tracking_min_tracked_points=int(data.get("tracking_min_tracked_points", 6)),
            tracking_win_size=int(data.get("tracking_win_size", 21)),
            tracking_max_level=int(data.get("tracking_max_level", 3)),
        )


@dataclass(frozen=True, slots=True)
class BatchVisualizationConfig:
    """Paths, filename rules, and execution behavior for batch rendering."""

    video_dir: Path
    graph_dir: Path
    output_dir: Path
    frame_output_root: Path | None = None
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
            raise ValueError(
                "Missing required batch path(s): " + ", ".join(sorted(missing))
            )
        return cls(
            video_dir=Path(str(data["video_dir"])).expanduser(),
            graph_dir=Path(str(data["graph_dir"])).expanduser(),
            output_dir=Path(str(data["output_dir"])).expanduser(),
            frame_output_root=_optional_path(data.get("frame_output_root")),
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
            raise ValueError("The YAML configuration root must be a mapping.")
        return cls.from_mapping(payload)
