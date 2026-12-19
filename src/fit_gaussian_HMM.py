"""Fit Gaussian HMMs to masked fMRI runs on a shared voxel grid."""

import warnings

import numpy as np
from hmmlearn.hmm import GaussianHMM
from sklearn.decomposition import FastICA, PCA
from sklearn.preprocessing import StandardScaler


def fit_grid(runs, components, state_counts, *, method="ica", covariance="full", restarts=10):
    """Fit each (dimension, state count) pair to the same set of runs.

    Each run is a time-by-voxel array with the same voxel order. A missing
    fit (None) means no restart passed the convergence and occupancy checks.
    """
    if not len(runs) or any(run.ndim != 2 or run.shape[1] != runs[0].shape[1] for run in runs):
        raise ValueError("Supply time-by-voxel arrays with matching columns.")
    lengths = np.array([len(run) for run in runs])
    if lengths.min() < 2:
        raise ValueError("Each run needs at least two time points.")

    # Keep voxels with usable signal in every run.
    valid = np.ones(runs[0].shape[1], dtype=bool)
    for run in runs:
        finite = np.isfinite(run).all(axis=0)
        valid &= finite
        valid[finite] &= run[:, finite].std(axis=0, ddof=1, dtype=np.float64) > 1e-8

    x = np.concatenate([run[:, valid] for run in runs], dtype=np.float32)
    state_counts = tuple(state_counts)
    decompositions, fits = {}, {}
    for d in components:
        if not 1 <= d <= min(x.shape):
            raise ValueError(f"Cannot extract {d} components from shape {x.shape}.")
        courses, basis = decompose(x, d, method)
        z, basis["scaler_scale"] = standardize_runs(courses, lengths)
        decompositions[d] = basis

        for k in state_counts:
            fits[d, k] = fit_hmm(z, lengths, k, covariance, restarts)

    return {
        "run_lengths": lengths,
        "valid_voxels": np.flatnonzero(valid),
        "decomp_results": decompositions,
        "hmm_results": fits,
    }


def decompose(x, d, method):
    """Return component time courses and the basis for spatial reconstruction."""
    if method == "pca":
        pca = PCA(n_components=d, random_state=0)
        return pca.fit_transform(x), {"method": "pca", "pca": pca}
    if method != "ica":
        raise ValueError("Choose 'pca' or 'ica'.")

    # Spatial ICA treats voxels as samples, so the mixing matrix holds time courses.
    ica = FastICA(n_components=d, whiten="unit-variance", max_iter=2000,
                  tol=1e-4, random_state=0)
    maps = ica.fit_transform(x.T)
    courses = ica.mixing_.copy()

    # Orient each map so its largest absolute loading is positive.
    flip = -maps.min(axis=0) > maps.max(axis=0)
    maps[:, flip] *= -1
    courses[:, flip] *= -1
    return courses, {"method": "ica", "spatial_maps": maps}


def standardize_runs(courses, lengths):
    """Remove run-specific offsets and retain scales for the brain map."""
    z = np.empty_like(courses, dtype=np.float32)
    scales = []
    start = 0
    for length in lengths:
        stop = start + length
        scaler = StandardScaler()
        z[start:stop] = scaler.fit_transform(courses[start:stop])
        scales.append(scaler.scale_)
        start = stop
    return z, np.stack(scales)


def fit_hmm(z, lengths, k, covariance, restarts):
    """Compare training likelihoods only across restarts of the same model."""
    minimum = max(5, int(np.ceil(0.0005 * len(z))))
    if covariance == "full":
        minimum = max(minimum, 2 * z.shape[1])
    if k * minimum > len(z):
        return None

    best = None
    best_score = -np.inf
    for i in range(restarts):
        model = GaussianHMM(n_components=k, covariance_type=covariance,
                            n_iter=500, tol=1e-4, random_state=1000 * i + k)
        # Passing lengths keeps the last scan of one run separate from the next.
        try:
            model.fit(z, lengths)
            if not model.monitor_.converged:
                continue
            labels = model.predict(z, lengths)
            counts = np.bincount(labels, minlength=k)
            if counts.min() < minimum:
                continue
            score = model.score(z, lengths)
        except (ValueError, np.linalg.LinAlgError) as error:
            warnings.warn(f"Skipping restart {i} for K={k}: {error}")
            continue

        if np.isfinite(score) and score > best_score:
            best_score = score
            best = model, labels, counts

    if best is None:
        return None

    model, labels, counts = best
    return {
        "training_ll": best_score,
        "viterbi_labels": labels,
        "posterior_proba": model.predict_proba(z, lengths),
        "effective_occupancy": counts / len(z),
        "transmat": model.transmat_,
        "means": model.means_,
        "covars": model.covars_,
    }
