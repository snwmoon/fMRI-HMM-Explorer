"""Separate persistence from switching and trace dominant cycles."""
from __future__ import annotations

import numpy as np

STRONG_EDGE_MIN_ABSOLUTE = 0.01
STRONG_EDGE_MIN_CONDITIONAL = 0.25


def state_change_transition_probabilities(values: np.ndarray) -> np.ndarray:
    """Return P(next different state | leaving current state).

    Diagonal entries are discarded before each source-state row is normalized.
    This is the transition matrix of the run-length-compressed state sequence.
    """

    matrix = np.asarray(values, dtype=np.float64).copy()
    if matrix.ndim not in {2, 3} or matrix.shape[-1] != matrix.shape[-2]:
        raise ValueError("values must be K×K or N×K×K")
    diagonal = np.arange(matrix.shape[-1])
    matrix[..., diagonal, diagonal] = 0.0
    totals = matrix.sum(axis=-1, keepdims=True)
    return np.divide(
        matrix,
        totals,
        out=np.full_like(matrix, np.nan),
        where=totals > 0,
    ).astype(np.float32)


def dominant_transition_cycles(
    transition: np.ndarray,
) -> tuple[list[dict[str, float | int]], list[list[int]]]:
    """Find cycles in the strongest qualifying off-diagonal edge per state."""

    transition = np.asarray(transition, dtype=np.float64)
    n_states = transition.shape[0]
    edges: list[dict[str, float | int]] = []
    next_state: dict[int, int] = {}
    for source in range(n_states):
        leaving = max(1.0 - float(transition[source, source]), 0.0)
        candidates = transition[source].copy()
        candidates[source] = -np.inf
        target = int(np.argmax(candidates))
        absolute = float(transition[source, target])
        conditional = absolute / leaving if leaving > 1e-12 else 0.0
        if (
            absolute >= STRONG_EDGE_MIN_ABSOLUTE
            and conditional >= STRONG_EDGE_MIN_CONDITIONAL
        ):
            edges.append(
                {
                    "source": source,
                    "target": target,
                    "absolute": absolute,
                    "conditional": conditional,
                }
            )
            next_state[source] = target

    cycles: list[list[int]] = []
    seen_cycles: set[tuple[int, ...]] = set()
    for start in range(n_states):
        path: list[int] = []
        positions: dict[int, int] = {}
        current = start
        while current in next_state and current not in positions:
            positions[current] = len(path)
            path.append(current)
            current = next_state[current]
        if current in positions:
            cycle = path[positions[current] :]
            rotations = [tuple(cycle[index:] + cycle[:index]) for index in range(len(cycle))]
            canonical = min(rotations)
            if canonical not in seen_cycles:
                seen_cycles.add(canonical)
                cycles.append(list(canonical))
    return edges, cycles
