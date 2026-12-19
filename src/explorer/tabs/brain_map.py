"""Project state offsets onto selected voxels in the retained feature space."""
from __future__ import annotations

from typing import Any

import numpy as np


def _brain_slice_values(
    decomposition: dict[str, Any],
    sorted_means: np.ndarray,
    brain_geometry: dict[str, Any] | None,
) -> np.ndarray:
    """Reconstruct state maps at voxels shown in cached x/y/z slices."""

    if brain_geometry is None:
        return np.empty((len(sorted_means), 0), dtype=np.float32)
    qc_indices = np.asarray(brain_geometry.get("brain_qc_indices", []), dtype=np.int32)
    if not len(qc_indices):
        return np.empty((len(sorted_means), 0), dtype=np.float32)

    scale = np.asarray(decomposition["scaler_scale"], dtype=np.float32)
    if scale.ndim == 2:
        scale = np.mean(scale, axis=0)
    weights = np.asarray(sorted_means, dtype=np.float32) * scale
    if decomposition["method"] == "pca":
        spatial_basis = np.asarray(decomposition["pca"].components_, dtype=np.float32)
    else:
        spatial_basis = np.asarray(decomposition["spatial_maps"], dtype=np.float32).T
    if int(np.max(qc_indices)) >= spatial_basis.shape[1]:
        raise ValueError(
            "Brain geometry/decomposition mismatch: "
            f"slice index {int(np.max(qc_indices))} vs {spatial_basis.shape[1]} voxels"
        )
    return (weights @ spatial_basis[:, qc_indices]).astype(np.float32)
