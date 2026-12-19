"""Compress time-point correlations and outline repeated state episodes."""
from __future__ import annotations

from typing import Any

import numpy as np

CORRELATION_QUANTIZATION_SCALE = 32767.0


def pack_correlation_upper(matrix: np.ndarray) -> np.ndarray:
    """Quantize one symmetric correlation matrix's upper triangle."""

    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError(f"Expected a square correlation matrix, got {values.shape}.")
    upper = values[np.triu_indices(values.shape[0])]
    return np.rint(
        np.clip(upper, -1.0, 1.0) * CORRELATION_QUANTIZATION_SCALE
    ).astype(np.int16)


def unpack_correlation_upper(packed: np.ndarray, n_tr: int) -> np.ndarray:
    """Restore a float32 symmetric matrix from its quantized upper triangle."""

    n_tr = int(n_tr)
    expected = n_tr * (n_tr + 1) // 2
    packed = np.asarray(packed, dtype=np.int16)
    if packed.ndim != 1 or len(packed) != expected:
        raise ValueError(
            f"Packed correlation has {len(packed)} values; expected {expected}."
        )
    matrix = np.empty((n_tr, n_tr), dtype=np.float32)
    upper = np.triu_indices(n_tr)
    values = packed.astype(np.float32) / CORRELATION_QUANTIZATION_SCALE
    matrix[upper] = values
    matrix[(upper[1], upper[0])] = values
    np.fill_diagonal(matrix, 1.0)
    return matrix


def _state_runs(labels: np.ndarray, state_rank: int) -> list[tuple[int, int]]:
    mask = np.asarray(labels) == int(state_rank)
    if not len(mask) or not np.any(mask):
        return []
    difference = np.diff(mask.astype(np.int8))
    starts = np.flatnonzero(difference == 1) + 1
    ends = np.flatnonzero(difference == -1) + 1
    if mask[0]:
        starts = np.r_[0, starts]
    if mask[-1]:
        ends = np.r_[ends, len(mask)]
    return list(zip(starts.astype(int).tolist(), ends.astype(int).tolist()))


def state_overlay_coordinates(
    cache: dict[str, Any], state_rank: int
) -> tuple[list[float | None], list[float | None]]:
    """Batch all same-state episode rectangles into one line trace."""

    runs = _state_runs(cache["viterbi"], int(state_rank))
    x_values: list[float | None] = []
    y_values: list[float | None] = []
    for x_start, x_end in runs:
        x0, x1 = x_start - 0.5, x_end - 0.5
        for y_start, y_end in runs:
            y0, y1 = y_start - 0.5, y_end - 0.5
            x_values.extend([x0, x1, x1, x0, x0, None])
            y_values.extend([y0, y0, y1, y1, y0, None])
    return x_values, y_values
