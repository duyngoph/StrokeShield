"""Rasterize a simplified QuickDraw vector drawing using the pilot's pixel convention."""
import cv2
import numpy as np


def render_sketch(strokes, size=512):
    if size < 64:
        raise ValueError('size must be at least 64 pixels')
    image = np.zeros((size, size), dtype=np.uint8)
    for xs, ys, *_ in strokes:
        xy = np.column_stack((xs, ys)).astype(np.float32)
        points = np.rint(xy / 255 * (size - 32) + 16).astype(np.int32)
        if len(points) == 1:
            cv2.circle(image, tuple(points[0]), 1, 255, -1)
        elif len(points) > 1:
            cv2.polylines(image, [points], False, 255, max(1, size // 256))
    return image
