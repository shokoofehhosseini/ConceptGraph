from __future__ import annotations

import pytest

from scene_graph.modules.visualization.dynamic_overlay.graph import DynamicSceneGraph


def payload() -> dict:
    return {
        "schema_version": "dynamic_scene_graph_v1.0",
        "video_id": "video",
        "metadata": {
            "width": 100,
            "height": 50,
            "coordinate_format": "xyxy_pixel",
        },
        "object_catalog": [],
        "frames": [
            {
                "frame_id": "frame_000",
                "frame_index": 0,
                "time_sec": 0.0,
                "objects": [],
                "relations": [],
            }
        ],
    }


def test_graph_parses_annotation_size() -> None:
    graph = DynamicSceneGraph(payload())
    assert graph.annotation_size == (100, 50)
    assert graph.first_time_sec == 0.0


def test_graph_rejects_wrong_coordinate_format() -> None:
    value = payload()
    value["metadata"]["coordinate_format"] = "xywh_pixel"
    with pytest.raises(ValueError, match="coordinate format"):
        DynamicSceneGraph(value)
