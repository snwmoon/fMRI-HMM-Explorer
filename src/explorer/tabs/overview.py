"""Compare equivalent labelings and run-level transition patterns."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


def _effective_state_count(labels: np.ndarray, K: int) -> float:
    occupancy = np.bincount(labels.astype(int), minlength=K) / len(labels)
    occupancy = occupancy[occupancy > 0]
    return float(np.exp(-np.sum(occupancy * np.log(occupancy))))


def _hungarian_perm(labels_a: np.ndarray, labels_b: np.ndarray, K: int) -> np.ndarray:
    confusion = np.zeros((K, K), dtype=np.float64)
    np.add.at(confusion, (labels_a.astype(int), labels_b.astype(int)), 1)
    row_indices, column_indices = linear_sum_assignment(-confusion)
    permutation = np.empty(K, dtype=int)
    permutation[column_indices] = row_indices
    return permutation


def _sequence_agreement(
    labels_a: np.ndarray, labels_b: np.ndarray, permutation: np.ndarray
) -> float:
    return float(np.mean(labels_a.astype(int) == permutation[labels_b.astype(int)]))


def _transition_profiles(cache: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    counts = np.asarray(cache["transition_count_by_run"], dtype=np.float64)
    n_runs, n_states, _ = counts.shape
    profiles = np.full_like(counts, np.nan, dtype=np.float64)
    for run in range(n_runs):
        for source in range(n_states):
            outgoing = counts[run, source].copy()
            outgoing[source] = 0
            total = float(np.sum(outgoing))
            if total > 0:
                profiles[run, source] = outgoing / total

    similarity = np.full((n_runs, n_runs), np.nan, dtype=np.float64)
    shared_sources = np.zeros((n_runs, n_runs), dtype=np.int16)
    for first in range(n_runs):
        for second in range(n_runs):
            common = np.all(np.isfinite(profiles[[first, second]]), axis=(0, 2))
            shared_sources[first, second] = int(np.sum(common))
            if not np.any(common):
                continue
            left = profiles[first, common].ravel()
            right = profiles[second, common].ravel()
            denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
            if denominator > 0:
                similarity[first, second] = float(np.dot(left, right) / denominator)
    return similarity, shared_sources
