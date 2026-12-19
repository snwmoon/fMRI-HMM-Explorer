"""Count changes within a stimulus category, excluding run boundaries."""
from __future__ import annotations

import numpy as np


def _row_probabilities(counts: np.ndarray) -> np.ndarray:
    totals = counts.sum(axis=-1, keepdims=True)
    return np.divide(
        counts,
        totals,
        out=np.full_like(counts, np.nan, dtype=np.float64),
        where=totals > 0,
    )


def event_transition_probabilities(
    viterbi: np.ndarray,
    event_labels: np.ndarray,
    event_types: np.ndarray,
    run_lengths: np.ndarray,
    n_states: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return run x event x directed-edge probabilities and raw counts."""

    starts = np.r_[0, np.cumsum(run_lengths, dtype=np.int64)[:-1]]
    stops = np.cumsum(run_lengths, dtype=np.int64)
    counts = np.zeros(
        (len(run_lengths), len(event_types), n_states, n_states), dtype=np.int32
    )
    for run, (start, stop) in enumerate(zip(starts, stops, strict=True)):
        for tr in range(int(start), int(stop) - 1):
            if event_labels[tr] != event_labels[tr + 1]:
                continue
            if viterbi[tr] == viterbi[tr + 1]:
                continue
            matches = np.flatnonzero(event_types == event_labels[tr])
            if len(matches):
                counts[run, int(matches[0]), int(viterbi[tr]), int(viterbi[tr + 1])] += 1
    return _row_probabilities(counts), counts
