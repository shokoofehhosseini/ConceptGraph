from __future__ import annotations

import numpy as np

from scene_graph.modules.config.dynamic_overlay_config import OverlayStyle
from scene_graph.modules.visualization.dynamic_overlay.models import BoundingBox, SceneObject
from scene_graph.modules.visualization.dynamic_overlay.renderer import ObjectOverlayRenderer


def test_renderer_changes_pixels() -> None:
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    obj = SceneObject(
        object_id="wall_1",
        label="interior wall",
        category="background",
        bbox=BoundingBox(0, 0, 50, 50),
    )
    output = ObjectOverlayRenderer(OverlayStyle()).draw(
        image,
        (obj,),
        annotation_size=(100, 50),
    )
    assert output.shape == image.shape
    assert np.any(output != image)
