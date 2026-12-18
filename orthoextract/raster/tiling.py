"""Tile-grid generation and blending windows (pure NumPy, no GIS dependencies).

Coordinates are in the *working grid* (the raster after optional resampling to
``target_gsd``). A tile is a fixed-size square window; tiles near the bottom /
right edge are shifted inwards so they stay fully inside the image whenever the
image is at least one tile large. Images smaller than a tile produce a single
tile that is read with boundless padding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Tile:
    index: int
    row: int  # top row in working grid
    col: int  # left column in working grid
    size: int  # tile edge length in px (square)

    @property
    def row_end(self) -> int:
        return self.row + self.size

    @property
    def col_end(self) -> int:
        return self.col + self.size

    def clipped(self, height: int, width: int) -> tuple[int, int, int, int]:
        """(row0, row1, col0, col1) of the tile clipped to the image extent."""
        return (
            max(self.row, 0),
            min(self.row_end, height),
            max(self.col, 0),
            min(self.col_end, width),
        )


def _starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def generate_tiles(height: int, width: int, tile_size: int, overlap: int) -> list[Tile]:
    """Return overlapping tiles covering an image of the given size."""
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    if overlap < 0 or overlap * 2 >= tile_size:
        raise ValueError("overlap must be >= 0 and smaller than half the tile size")
    if height <= 0 or width <= 0:
        return []
    stride = tile_size - overlap
    tiles = []
    for r in _starts(height, tile_size, stride):
        for c in _starts(width, tile_size, stride):
            tiles.append(Tile(len(tiles), r, c, tile_size))
    return tiles


def blend_window(size: int, overlap: int, mode: str = "cosine", min_weight: float = 1e-3) -> np.ndarray:
    """2-D weight window that down-weights tile borders.

    Predictions near tile edges are less reliable (missing context); weighting the
    centre of each tile higher removes visible seams when overlapping tiles are
    averaged. Weights never reach zero so image-border pixels covered by a single
    tile are still normalised correctly.
    """
    if mode == "none" or overlap <= 0:
        return np.ones((size, size), dtype=np.float32)
    ramp_len = max(overlap, 1)
    x = np.arange(size, dtype=np.float32)
    dist = np.minimum(x + 0.5, size - x - 0.5)  # distance from nearest edge
    t = np.clip(dist / ramp_len, 0.0, 1.0)
    if mode == "cosine":
        w1 = np.sin(t * np.pi / 2) ** 2
    elif mode == "linear":
        w1 = t
    else:
        raise ValueError(f"Unknown blend mode: {mode}")
    w1 = np.maximum(w1, min_weight).astype(np.float32)
    return np.outer(w1, w1)


def tiles_in_rows(tiles: list[Tile], row0: int, row1: int) -> list[Tile]:
    """Tiles that intersect rows [row0, row1)."""
    return [t for t in tiles if t.row < row1 and t.row_end > row0]


def merge_tiles_in_memory(
    predictions: dict[int, np.ndarray],
    tiles: list[Tile],
    height: int,
    width: int,
    overlap: int,
    mode: str = "cosine",
) -> np.ndarray:
    """Blend per-tile predictions (C, size, size) into a (C, height, width) array.

    Used by tests and small images; the production path streams strips from the
    on-disk tile cache (see ``inference.merge``) with the identical maths.
    """
    if not predictions:
        raise ValueError("No predictions to merge")
    channels = next(iter(predictions.values())).shape[0]
    acc = np.zeros((channels, height, width), dtype=np.float32)
    wsum = np.zeros((height, width), dtype=np.float32)
    by_index = {t.index: t for t in tiles}
    for idx, pred in predictions.items():
        t = by_index[idx]
        w = blend_window(t.size, overlap, mode)
        r0, r1, c0, c1 = t.clipped(height, width)
        pr0, pc0 = r0 - t.row, c0 - t.col
        sl = (slice(pr0, pr0 + (r1 - r0)), slice(pc0, pc0 + (c1 - c0)))
        acc[:, r0:r1, c0:c1] += pred[(slice(None),) + sl] * w[sl]
        wsum[r0:r1, c0:c1] += w[sl]
    return acc / np.maximum(wsum, 1e-6)
