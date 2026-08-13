"""Stateful keyframe-to-keyframe object tracking for sparse annotations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

import cv2
import numpy as np

from ...config.dynamic_overlay_config import VideoVisualizationOptions
from .graph import DynamicSceneGraph
from .interpolation import LinearInterpolationSampler
from .models import BoundingBox, SceneObject


@dataclass(slots=True)
class _TrackedObject:
    obj: SceneObject
    points: np.ndarray  # shape (N, 1, 2), float32


@dataclass(slots=True)
class _TrackingState:
    prev_gray: np.ndarray
    frame_index: int
    time_sec: float
    segment_key: tuple[float, float]
    tracks: dict[str, _TrackedObject]


class KeyframeTrackingSampler:
    """Track objects through intermediate frames and reset at annotation keyframes.

    The sampler uses sparse Lucas-Kanade optical flow between consecutive video
    frames, seeded from the annotated boxes. This improves alignment for moving
    objects compared with timestamp-only interpolation while still snapping back
    to the annotation sequence at keyframes.
    """

    def __init__(
        self,
        *,
        annotation_blend_weight: float = 0.15,
        max_corners: int = 40,
        quality_level: float = 0.01,
        min_distance: float = 4.0,
        block_size: int = 7,
        min_tracked_points: int = 6,
        win_size: int = 21,
        max_level: int = 3,
    ) -> None:
        self.annotation_blend_weight = float(min(max(annotation_blend_weight, 0.0), 1.0))
        self.max_corners = int(max_corners)
        self.quality_level = float(quality_level)
        self.min_distance = float(min_distance)
        self.block_size = int(block_size)
        self.min_tracked_points = int(min_tracked_points)
        self.win_size = int(win_size)
        self.max_level = int(max_level)
        self._linear_sampler = LinearInterpolationSampler()
        self._state: _TrackingState | None = None

    def reset(self) -> None:
        self._state = None

    def objects_at(
        self,
        graph: DynamicSceneGraph,
        time_sec: float,
        *,
        frame_bgr: np.ndarray | None = None,
        frame_index: int | None = None,
    ) -> tuple[SceneObject, ...]:
        if frame_bgr is None:
            raise ValueError("Tracking requires the current video frame (frame_bgr).")
        if frame_index is None:
            raise ValueError("Tracking requires the current frame index.")

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        previous_ann, following_ann, _ = graph.surrounding_frames(time_sec)
        segment_key = (previous_ann.time_sec, following_ann.time_sec)
        target_objects = self._linear_sampler.objects_at(graph, time_sec)
        target_by_id = {obj.object_id: obj for obj in target_objects}

        if self._needs_reset(frame_index, time_sec, segment_key):
            tracks = {
                obj.object_id: self._create_track(gray, obj)
                for obj in target_objects
                if obj.visible
            }
            self._state = _TrackingState(
                prev_gray=gray,
                frame_index=frame_index,
                time_sec=time_sec,
                segment_key=segment_key,
                tracks=tracks,
            )
            return tuple(track.obj for track in tracks.values())

        assert self._state is not None
        new_tracks: dict[str, _TrackedObject] = {}

        for object_id, existing_track in self._state.tracks.items():
            target_obj = target_by_id.get(object_id)
            updated = self._advance_track(existing_track, self._state.prev_gray, gray)
            if updated is None:
                if target_obj is not None and target_obj.visible:
                    updated = self._create_track(gray, target_obj)
                else:
                    continue
            elif target_obj is not None and self.annotation_blend_weight > 0.0:
                blended_bbox = updated.obj.bbox.interpolate(
                    target_obj.bbox,
                    self.annotation_blend_weight,
                )
                updated = replace(
                    updated,
                    obj=replace(
                        updated.obj,
                        bbox=blended_bbox,
                        confidence=max(updated.obj.confidence, target_obj.confidence),
                    ),
                )

            updated = self._maybe_reseed_points(gray, updated)
            new_tracks[object_id] = updated

        for object_id, target_obj in target_by_id.items():
            if object_id in new_tracks or not target_obj.visible:
                continue
            new_tracks[object_id] = self._create_track(gray, target_obj)

        self._state = _TrackingState(
            prev_gray=gray,
            frame_index=frame_index,
            time_sec=time_sec,
            segment_key=segment_key,
            tracks=new_tracks,
        )
        return tuple(track.obj for track in new_tracks.values())

    def _needs_reset(
        self,
        frame_index: int,
        time_sec: float,
        segment_key: tuple[float, float],
    ) -> bool:
        state = self._state
        if state is None:
            return True
        if frame_index != state.frame_index + 1:
            return True
        if time_sec < state.time_sec:
            return True
        if segment_key != state.segment_key:
            return True
        return False

    def _create_track(self, gray: np.ndarray, obj: SceneObject) -> _TrackedObject:
        points = self._seed_points(gray, obj.bbox)
        return _TrackedObject(obj=obj, points=points)

    def _maybe_reseed_points(
        self,
        gray: np.ndarray,
        tracked: _TrackedObject,
    ) -> _TrackedObject:
        if tracked.points.shape[0] >= self.min_tracked_points:
            return tracked
        return replace(tracked, points=self._seed_points(gray, tracked.obj.bbox))

    def _advance_track(
        self,
        tracked: _TrackedObject,
        prev_gray: np.ndarray,
        gray: np.ndarray,
    ) -> _TrackedObject | None:
        if tracked.points.shape[0] == 0:
            return None

        next_points, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            gray,
            tracked.points,
            None,
            winSize=(self.win_size, self.win_size),
            maxLevel=self.max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        if next_points is None or status is None:
            return None

        status_mask = status.reshape(-1).astype(bool)
        old_pts = tracked.points.reshape(-1, 2)[status_mask]
        new_pts = next_points.reshape(-1, 2)[status_mask]
        finite_mask = np.isfinite(old_pts).all(axis=1) & np.isfinite(new_pts).all(axis=1)
        old_pts = old_pts[finite_mask]
        new_pts = new_pts[finite_mask]
        if len(new_pts) < max(2, self.min_tracked_points // 2):
            return None

        new_bbox = self._transform_bbox(tracked.obj.bbox, old_pts, new_pts)
        return _TrackedObject(
            obj=replace(tracked.obj, bbox=new_bbox),
            points=new_pts.reshape(-1, 1, 2).astype(np.float32),
        )

    def _transform_bbox(
        self,
        bbox: BoundingBox,
        old_pts: np.ndarray,
        new_pts: np.ndarray,
    ) -> BoundingBox:
        transform, inliers = cv2.estimateAffinePartial2D(
            old_pts,
            new_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
            maxIters=2000,
            confidence=0.99,
            refineIters=10,
        )

        if transform is not None and inliers is not None and int(inliers.sum()) >= 2:
            corners = np.array(
                [
                    [bbox.x1, bbox.y1],
                    [bbox.x2, bbox.y1],
                    [bbox.x2, bbox.y2],
                    [bbox.x1, bbox.y2],
                ],
                dtype=np.float32,
            )
            transformed = cv2.transform(corners[None, :, :], transform)[0]
            x_values = transformed[:, 0]
            y_values = transformed[:, 1]
            x1, x2 = float(np.min(x_values)), float(np.max(x_values))
            y1, y2 = float(np.min(y_values)), float(np.max(y_values))
            if x2 > x1 and y2 > y1:
                return BoundingBox(x1, y1, x2, y2)

        deltas = new_pts - old_pts
        dx, dy = np.median(deltas, axis=0)
        return BoundingBox(
            bbox.x1 + float(dx),
            bbox.y1 + float(dy),
            bbox.x2 + float(dx),
            bbox.y2 + float(dy),
        )

    def _seed_points(self, gray: np.ndarray, bbox: BoundingBox) -> np.ndarray:
        height, width = gray.shape[:2]
        clipped = bbox.clipped(width, height)
        x1, y1, x2, y2 = clipped.as_int_xyxy()
        if x2 <= x1 or y2 <= y1:
            return self._fallback_points(clipped)

        mask = np.zeros_like(gray)
        mask[y1:y2, x1:x2] = 255
        points = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            mask=mask,
            blockSize=self.block_size,
        )
        if points is None or len(points) == 0:
            return self._fallback_points(clipped)
        return points.astype(np.float32)

    @staticmethod
    def _fallback_points(bbox: BoundingBox) -> np.ndarray:
        cx, cy = bbox.center
        points = np.array(
            [
                [bbox.x1, bbox.y1],
                [bbox.x2, bbox.y1],
                [bbox.x2, bbox.y2],
                [bbox.x1, bbox.y2],
                [cx, bbox.y1],
                [bbox.x2, cy],
                [cx, bbox.y2],
                [bbox.x1, cy],
                [cx, cy],
            ],
            dtype=np.float32,
        )
        return points.reshape(-1, 1, 2)


def build_tracking_sampler(options: VideoVisualizationOptions) -> KeyframeTrackingSampler:
    return KeyframeTrackingSampler(
        annotation_blend_weight=options.tracking_annotation_blend_weight,
        max_corners=options.tracking_max_corners,
        quality_level=options.tracking_quality_level,
        min_distance=options.tracking_min_distance,
        block_size=options.tracking_block_size,
        min_tracked_points=options.tracking_min_tracked_points,
        win_size=options.tracking_win_size,
        max_level=options.tracking_max_level,
    )
