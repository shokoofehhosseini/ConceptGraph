"""Backward-compatible imports for the refactored dynamic overlay package.

New code should import from::

    scene_graph.modules.visualization.dynamic_overlay
"""

from ..config.dynamic_overlay_config import OverlayStyle, VideoVisualizationOptions
from .dynamic_overlay import (
    AnnotationFrame,
    BoundingBox,
    DynamicGraphVideoVisualizer,
    DynamicSceneGraph,
    FrameSampler,
    LinearInterpolationSampler,
    NearestFrameSampler,
    KeyframeTrackingSampler,
    ObjectCatalogEntry,
    ObjectOverlayRenderer,
    SceneObject,
    build_frame_sampler,
)

__all__ = [
    "AnnotationFrame",
    "BoundingBox",
    "DynamicGraphVideoVisualizer",
    "DynamicSceneGraph",
    "FrameSampler",
    "LinearInterpolationSampler",
    "NearestFrameSampler",
    "KeyframeTrackingSampler",
    "ObjectCatalogEntry",
    "ObjectOverlayRenderer",
    "OverlayStyle",
    "SceneObject",
    "VideoVisualizationOptions",
    "build_frame_sampler",
]
