"""Summarize Viterbi episodes separately within each run."""
from __future__ import annotations

import numpy as np


def _run_slices(run_lengths: np.ndarray) -> tuple[slice, ...]:
    stops = np.cumsum(run_lengths, dtype=np.int64)
    starts = np.r_[0, stops[:-1]]
    return tuple(
        slice(int(start), int(stop))
        for start, stop in zip(starts, stops, strict=True)
    )


def _nan_summary(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    finite = np.isfinite(values)
    counts = np.sum(finite, axis=0)
    totals = np.nansum(values, axis=0)
    mean = np.divide(
        totals,
        counts,
        out=np.full(values.shape[1:], np.nan, dtype=np.float64),
        where=counts > 0,
    )
    squared = np.nansum((values - mean[None, ...]) ** 2, axis=0)
    variance = np.divide(
        squared,
        counts,
        out=np.full(values.shape[1:], np.nan, dtype=np.float64),
        where=counts > 0,
    )
    return mean, np.sqrt(variance), counts


def _runwise_state_dynamics(
    labels: np.ndarray,
    n_states: int,
    run_lengths: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute occupancy, dwell, and empirical transitions without crossing runs."""

    slices = _run_slices(run_lengths)
    fo_by_run = np.zeros((len(slices), n_states), dtype=np.float64)
    active_tr_by_run = np.zeros((len(slices), n_states), dtype=np.int32)
    dwell_by_run = np.full((len(slices), n_states), np.nan, dtype=np.float64)
    episode_count_by_run = np.zeros((len(slices), n_states), dtype=np.int32)
    longest_dwell_by_run = np.zeros((len(slices), n_states), dtype=np.int32)
    transitions_by_run = np.full(
        (len(slices), n_states, n_states), np.nan, dtype=np.float64
    )
    transition_counts_by_run = np.zeros(
        (len(slices), n_states, n_states), dtype=np.int32
    )
    switching_rate_by_run = np.zeros(len(slices), dtype=np.float64)
    mean_episode_length_by_run = np.zeros(len(slices), dtype=np.float64)
    visited_state_count_by_run = np.zeros(len(slices), dtype=np.int16)

    for run_index, run_slice in enumerate(slices):
        run_labels = np.asarray(labels[run_slice], dtype=np.int32)
        run_counts = np.bincount(run_labels, minlength=n_states)
        active_tr_by_run[run_index] = run_counts
        fo_by_run[run_index] = run_counts / max(len(run_labels), 1)
        visited_state_count_by_run[run_index] = int(np.sum(run_counts > 0))

        dwell_lists: list[list[int]] = [[] for _ in range(n_states)]
        if len(run_labels):
            start = 0
            for index in range(1, len(run_labels) + 1):
                if index == len(run_labels) or run_labels[index] != run_labels[start]:
                    state = int(run_labels[start])
                    dwell_lists[state].append(index - start)
                    start = index
        total_episodes = sum(len(values) for values in dwell_lists)
        mean_episode_length_by_run[run_index] = (
            len(run_labels) / total_episodes if total_episodes else 0.0
        )
        for state, values in enumerate(dwell_lists):
            if not values:
                continue
            dwell_by_run[run_index, state] = float(np.mean(values))
            episode_count_by_run[run_index, state] = len(values)
            longest_dwell_by_run[run_index, state] = max(values)

        transition_counts = np.zeros((n_states, n_states), dtype=np.float64)
        if len(run_labels) > 1:
            np.add.at(transition_counts, (run_labels[:-1], run_labels[1:]), 1)
            switching_rate_by_run[run_index] = float(
                np.mean(run_labels[:-1] != run_labels[1:])
            )
        transition_counts_by_run[run_index] = transition_counts.astype(np.int32)
        row_totals = transition_counts.sum(axis=1)
        observed_rows = row_totals > 0
        transitions_by_run[run_index, observed_rows] = (
            transition_counts[observed_rows] / row_totals[observed_rows, None]
        )

    dwell_mean, dwell_std, _ = _nan_summary(dwell_by_run)
    transition_mean, transition_std, transition_n = _nan_summary(transitions_by_run)
    return {
        "fo_by_run": fo_by_run.astype(np.float32),
        "active_tr_by_run": active_tr_by_run,
        "fo_run_mean": np.mean(fo_by_run, axis=0).astype(np.float32),
        "fo_run_std": np.std(fo_by_run, axis=0).astype(np.float32),
        "state_run_coverage": np.sum(fo_by_run > 0, axis=0).astype(np.int16),
        "dwell_by_run": dwell_by_run.astype(np.float32),
        "episode_count_by_run": episode_count_by_run,
        "longest_dwell_by_run": longest_dwell_by_run,
        "dwell_run_mean": dwell_mean.astype(np.float32),
        "dwell_run_std": dwell_std.astype(np.float32),
        "transition_by_run": transitions_by_run.astype(np.float32),
        "transition_count_by_run": transition_counts_by_run,
        "transition_run_mean": transition_mean.astype(np.float32),
        "transition_run_std": transition_std.astype(np.float32),
        "transition_run_n": transition_n.astype(np.int16),
        "switching_rate_by_run": switching_rate_by_run.astype(np.float32),
        "mean_episode_length_by_run": mean_episode_length_by_run.astype(np.float32),
        "visited_state_count_by_run": visited_state_count_by_run,
    }
