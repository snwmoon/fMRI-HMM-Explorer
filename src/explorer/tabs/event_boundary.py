"""Define event windows within runs and normalize time courses."""
from __future__ import annotations

import numpy as np

from .state_dynamics import _run_slices


def _runwise_zscore(values: np.ndarray, run_lengths: np.ndarray) -> np.ndarray:
    output = np.zeros_like(values, dtype=np.float32)
    for run_slice in _run_slices(run_lengths):
        local = np.asarray(values[run_slice], dtype=np.float64)
        mean = np.mean(local, axis=0, keepdims=True)
        scale = np.std(local, axis=0, keepdims=True)
        output[run_slice] = np.divide(
            local - mean,
            scale,
            out=np.zeros_like(local),
            where=scale > 1e-12,
        )
    return output


def _event_windows(
    event_context: dict[str, np.ndarray],
    run_lengths: np.ndarray,
) -> dict[str, np.ndarray]:
    onsets = np.asarray(event_context["event_onsets"], dtype=np.int32)
    names = np.asarray(event_context["event_names"], dtype="U16")
    run_stops = np.cumsum(run_lengths, dtype=np.int64)
    run_starts = np.r_[0, run_stops[:-1]]
    event_run = np.searchsorted(run_stops, onsets, side="right").astype(np.int16)
    stops = np.empty_like(onsets)
    labels = []
    type_counts: dict[tuple[int, str], int] = {}
    for index, (onset, name, run_index) in enumerate(
        zip(onsets, names, event_run, strict=True)
    ):
        next_onset = (
            int(onsets[index + 1])
            if index + 1 < len(onsets) and event_run[index + 1] == run_index
            else int(run_stops[run_index])
        )
        stops[index] = max(int(onset) + 1, next_onset)
        key = (int(run_index), str(name))
        type_counts[key] = type_counts.get(key, 0) + 1
        local_onset = int(onset - run_starts[run_index])
        labels.append(
            f"Run {run_index + 1} · {name} {type_counts[key]} · TR {local_onset}"
        )
    return {
        "event_window_onset": onsets,
        "event_window_stop": stops,
        "event_window_type": names,
        "event_window_run_index": event_run,
        "event_window_label": np.asarray(labels, dtype="U96"),
    }
