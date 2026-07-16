"""OpenCV renderer for object bounding boxes and labels."""

from __future__ import annotations

from typing import Iterable, Mapping

import cv2
import numpy as np

from ...config.dynamic_overlay_config import OverlayStyle
from .models import BoundingBox, SceneObject


class ObjectOverlayRenderer:
    """Draw category-colored object boxes on one BGR image."""

    CATEGORY_COLORS: Mapping[str, tuple[int, int, int]] = {
        "person": (60, 220, 60),
        "body_part": (0, 180, 255),
        "tool": (255, 180, 0),
        "clothing_accessory": (220, 80, 220),
        "background_object": (220, 220, 70),
        "background": (150, 150, 150),
        "unknown": (255, 255, 255),
    }

    def __init__(
        self,
        style: OverlayStyle | None = None,
        category_colors: Mapping[str, tuple[int, int, int]] | None = None,
    ) -> None:
        self.style = style or OverlayStyle()
        self.category_colors = dict(self.CATEGORY_COLORS)
        if category_colors:
            self.category_colors.update(category_colors)

    def draw(
        self,
        frame_bgr: np.ndarray,
        objects: Iterable[SceneObject],
        annotation_size: tuple[int, int],
    ) -> np.ndarray:
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame_bgr must be an HxWx3 BGR image.")
        annotation_width, annotation_height = annotation_size
        if annotation_width <= 0 or annotation_height <= 0:
            raise ValueError("annotation_size values must be positive.")

        output = frame_bgr.copy()
        video_height, video_width = output.shape[:2]
        x_scale = video_width / annotation_width
        y_scale = video_height / annotation_height

        for obj in objects:
            bbox = obj.bbox.scale(x_scale, y_scale).clipped(video_width, video_height)
            self._draw_object(output, obj, bbox)
        return output

    def _draw_object(
        self,
        frame_bgr: np.ndarray,
        obj: SceneObject,
        bbox: BoundingBox,
    ) -> None:
        x1, y1, x2, y2 = bbox.as_int_xyxy()
        color = self.category_colors.get(obj.category, self.category_colors["unknown"])
        cv2.rectangle(
            frame_bgr,
            (x1, y1),
            (x2, y2),
            color,
            self.style.box_thickness,
            cv2.LINE_AA,
        )

        text = self._format_label(obj)
        (text_width, text_height), baseline = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            self.style.font_scale,
            self.style.text_thickness,
        )
        padding = self.style.label_padding
        label_height = text_height + baseline + 2 * padding
        label_width = text_width + 2 * padding

        frame_height, frame_width = frame_bgr.shape[:2]
        label_left = min(max(x1, 0), max(frame_width - 1, 0))
        label_right = min(frame_width - 1, label_left + label_width)

        if y1 >= label_height:
            label_top = y1 - label_height
            label_bottom = y1
        else:
            label_top = y1
            label_bottom = min(frame_height - 1, y1 + label_height)

        cv2.rectangle(
            frame_bgr,
            (label_left, label_top),
            (label_right, label_bottom),
            color,
            -1,
        )
        text_y = min(
            frame_height - baseline - 1,
            label_top + padding + text_height,
        )
        cv2.putText(
            frame_bgr,
            text,
            (label_left + padding, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            self.style.font_scale,
            (0, 0, 0),
            self.style.text_thickness,
            cv2.LINE_AA,
        )

    def _format_label(self, obj: SceneObject) -> str:
        if self.style.label_mode == "id":
            text = obj.object_id
        elif self.style.label_mode == "label":
            text = obj.label
        else:
            text = f"{obj.object_id} | {obj.label}"
        if self.style.show_confidence:
            text += f" ({obj.confidence:.2f})"
        return text
