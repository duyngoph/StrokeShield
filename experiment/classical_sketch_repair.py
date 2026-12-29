"""Blind binary sketch cleanup by a 3 x 3 closing and Zhang-Suen thinning.

Closing can join short breaks. Thinning reduces widened and overtraced
strokes to their centerlines. Parameters are fixed at the 256-pixel test scale.
Thinning reference: Zhang and Suen, CACM 1984, doi:10.1145/357994.358023.
"""
import cv2
import numpy as np


STRUCTURE = np.ones((3, 3), dtype=np.uint8)
NEIGHBOR_BITS = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], dtype=np.float32)


def thinning_tables():
    # Bit 0 is north. The eight bits follow the paper's clockwise p2 ... p9.
    patterns = np.arange(256, dtype=np.uint16)[:, None]
    pixels = (patterns >> np.arange(8)) & 1
    count = pixels.sum(axis=1)
    transitions = ((pixels == 0) & (np.roll(pixels, -1, axis=1) == 1)).sum(axis=1)
    north, east, south, west = pixels[:, ::2].T.astype(bool)
    edge = (count >= 2) & (count <= 6) & (transitions == 1)
    first = edge & ~(north & east & south) & ~(east & south & west)
    second = edge & ~(north & east & west) & ~(north & south & west)
    return (~first).astype('uint8'), (~second).astype('uint8')


KEEP = thinning_tables()


def repair(gray):
    """Return a uint8 ink=255 condition, given one uint8 ink=255 grayscale image."""
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError('Expected a single-channel uint8 sketch')
    ink = np.uint8(gray >= 128)
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, STRUCTURE)
    while True:
        before = cv2.countNonZero(ink)
        for table in KEEP:
            neighborhood = cv2.filter2D(ink, cv2.CV_8U, NEIGHBOR_BITS,
                                        borderType=cv2.BORDER_CONSTANT)
            ink &= cv2.LUT(neighborhood, table)
        if cv2.countNonZero(ink) == before:
            return ink * 255
