from __future__ import annotations

import numpy as np
import cv2

from scene_graph.modules.config.dynamic_overlay_config import VideoVisualizationOptions
from scene_graph.modules.visualization.dynamic_overlay.graph import DynamicSceneGraph
from scene_graph.modules.visualization.dynamic_overlay.tracking import KeyframeTrackingSampler


def graph() -> DynamicSceneGraph:
    return DynamicSceneGraph(
        {
            "schema_version": "dynamic_scene_graph_v1.0",
            "video_id": "video",
            "metadata": {
                "width": 100,
                "height": 100,
                "coordinate_format": "xyxy_pixel",
            },
            "frames": [
                {
                    "frame_id": "a",
                    "frame_index": 0,
                    "time_sec": 0.0,
                    "objects": [
                        {
                            "object_id": "object_1",
                            "label": "object",
                            "category": "tool",
                            "bbox": [10, 10, 30, 30],
                            "visible": True,
                        }
                    ],
                },
                {
                    "frame_id": "b",
                    "frame_index": 1,
                    "time_sec": 1.0,
                    "objects": [
                        {
                            "object_id": "object_1",
                            "label": "object",
                            "category": "tool",
                            "bbox": [60, 10, 80, 30],
                            "visible": True,
                        }
                    ],
                },
            ],
        }
    )


def make_frame(x1: int) -> np.ndarray:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    # textured patch so optical flow can latch onto corners.
    cv2.rectangle(frame, (x1, 10), (x1 + 20, 30), (255, 255, 255), -1)
    cv2.line(frame, (x1, 10), (x1 + 20, 30), (0, 0, 0), 1)
    cv2.line(frame, (x1 + 20, 10), (x1, 30), (0, 0, 0), 1)
    return frame


def test_tracking_sampler_moves_with_object() -> None:
    sampler = KeyframeTrackingSampler(annotation_blend_weight=0.0)
    obj_start = sampler.objects_at(graph(), 0.0, frame_bgr=make_frame(10), frame_index=0)[0]
    obj_next = sampler.objects_at(graph(), 0.1, frame_bgr=make_frame(16), frame_index=1)[0]

    assert obj_start.bbox.as_int_xyxy() == (10, 10, 30, 30)
    # The tracker should move the box along the actual object motion.
    assert obj_next.bbox.center[0] > obj_start.bbox.center[0] + 3.0
