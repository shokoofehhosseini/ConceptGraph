from __future__ import annotations

from scene_graph.modules.visualization.dynamic_overlay.graph import DynamicSceneGraph
from scene_graph.modules.visualization.dynamic_overlay.interpolation import (
    LinearInterpolationSampler,
    NearestFrameSampler,
)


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
                            "bbox": [0, 0, 10, 10],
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
                            "bbox": [10, 20, 30, 40],
                            "visible": True,
                        }
                    ],
                },
            ],
        }
    )


def test_linear_interpolation_at_midpoint() -> None:
    objects = LinearInterpolationSampler().objects_at(graph(), 0.5)
    assert len(objects) == 1
    assert objects[0].bbox.as_int_xyxy() == (5, 10, 20, 25)


def test_nearest_sampler_selects_following_frame() -> None:
    objects = NearestFrameSampler().objects_at(graph(), 0.75)
    assert objects[0].bbox.as_int_xyxy() == (10, 20, 30, 40)
