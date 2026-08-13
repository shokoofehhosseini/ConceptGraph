"""Timestamp sampling strategies for sparse dynamic graph annotations."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ...config.dynamic_overlay_config import VideoVisualizationOptions
from .graph import DynamicSceneGraph
from .models import SceneObject


class FrameSampler(Protocol):
    """Strategy interface for mapping video timestamps to annotated objects."""

    def objects_at(
        self,
        graph: DynamicSceneGraph,
        time_sec: float,
        *,
        frame_bgr: np.ndarray | None = None,
        frame_index: int | None = None,
    ) -> tuple[SceneObject, ...]:
        ...


class NearestFrameSampler:
    """Use the nearest annotated keyframe without changing its boxes."""

    def objects_at(
        self,
        graph: DynamicSceneGraph,
        time_sec: float,
        *,
        frame_bgr: np.ndarray | None = None,
        frame_index: int | None = None,
    ) -> tuple[SceneObject, ...]:
        previous, following, alpha = graph.surrounding_frames(time_sec)
        chosen = previous if alpha < 0.5 else following
        return chosen.visible_objects


class LinearInterpolationSampler:
    """Linearly interpolate matching object tracks between keyframes."""

    def objects_at(
        self,
        graph: DynamicSceneGraph,
        time_sec: float,
        *,
        frame_bgr: np.ndarray | None = None,
        frame_index: int | None = None,
    ) -> tuple[SceneObject, ...]:
        previous, following, alpha = graph.surrounding_frames(time_sec)
        if previous is following:
            return previous.visible_objects

        previous_by_id = {obj.object_id: obj for obj in previous.objects}
        following_by_id = {obj.object_id: obj for obj in following.objects}
        result: list[SceneObject] = []

        for object_id in sorted(previous_by_id.keys() | following_by_id.keys()):
            left = previous_by_id.get(object_id)
            right = following_by_id.get(object_id)

            if left is not None and right is not None:
                obj = left.interpolate(right, alpha)
                if obj.visible:
                    result.append(obj)
                continue

            # An object appearing in only one sample is shown only near that
            # sample. This prevents a stale box from spanning the full interval.
            if left is not None and alpha < 0.5 and left.visible:
                result.append(left)
            elif right is not None and alpha >= 0.5 and right.visible:
                result.append(right)

        return tuple(result)


def build_frame_sampler(
    mode: str,
    options: VideoVisualizationOptions | None = None,
) -> FrameSampler:
    if mode == "nearest":
        return NearestFrameSampler()
    if mode == "interpolate":
        return LinearInterpolationSampler()
    if mode == "track":
        from .tracking import build_tracking_sampler

        return build_tracking_sampler(options or VideoVisualizationOptions())
    raise ValueError(f"Unsupported interpolation mode: {mode!r}.")
