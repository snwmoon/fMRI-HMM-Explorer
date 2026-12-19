"""Fit a shared Gaussian HMM to voxels common to the selected runs.

Supply aligned time-by-voxel arrays, matching trusted fitted maskers and
one or more binary NIfTI masks. Multiple masks are combined by union.
Each run is standardized separately. Use a dedicated private output
directory for each input set. Only resume trusted local checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import joblib
import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np

import gc
import importlib.metadata
import pickle
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from typing import Any

from scipy.sparse.linalg import LinearOperator, svds
from sklearn.decomposition import FastICA, PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm
try:
    from hmmlearn.hmm import GaussianHMM
except ModuleNotFoundError:
    GaussianHMM = None

DEFAULT_COMPONENTS = (20, 30, 50, 80, 120, 170)
DEFAULT_K_GRID = (4, 8, 12, 16, 20, 25, 30, 40, 50, 60)
DEFAULT_MIN_OCCUPANCY_TRS = 5
DEFAULT_MIN_OCCUPANCY_FRAC = 5e-4
_RUN_FILE = re.compile(r"preprocessed_2D_session([1-9]\d*)_run([1-9]\d*)\.npy")


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def atomic_pickle_dump(payload: Any, output_path: Path) -> None:
    """Write a pickle atomically so an interrupted write cannot corrupt it."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        with tmp.open("wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, output_path)
    finally:
        if tmp.exists():
            tmp.unlink()


def load_checkpoint(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("rb") as handle:
        return pickle.load(handle)


def parse_run_spec(value: str) -> tuple[int, int]:
    """Parse a ``SESSION:RUN`` selector."""
    try:
        session_text, run_text = value.split(":", maxsplit=1)
        session, run = int(session_text), int(run_text)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid run selector {value!r}; expected SESSION:RUN."
        ) from exc
    if session <= 0 or run <= 0:
        raise ValueError(f"Session and run must be positive in {value!r}.")
    return session, run


def select_run_files(
    data_dir: Path,
    selection_mode: str,
    requested_runs: list[tuple[int, int]] | None,
) -> list[tuple[tuple[int, int], Path, Path]]:
    """Resolve run arrays and their fitted maskers in a directory."""
    available: dict[tuple[int, int], tuple[Path, Path]] = {}
    for array_path in data_dir.glob("preprocessed_2D_session*_run*.npy"):
        match = _RUN_FILE.fullmatch(array_path.name)
        if match is None:
            continue
        run_id = (int(match[1]), int(match[2]))
        masker_path = array_path.with_name(f"{array_path.stem}_masker.joblib")
        if not masker_path.is_file():
            raise FileNotFoundError(f"Run {run_id} is missing its masker: {masker_path}")
        if run_id in available:
            raise ValueError(f"Duplicate files for run {run_id} in {data_dir}.")
        available[run_id] = (array_path, masker_path)

    if selection_mode == "all":
        for masker_path in data_dir.glob("preprocessed_2D_session*_run*_masker.joblib"):
            array_path = masker_path.with_name(
                masker_path.name.removesuffix("_masker.joblib") + ".npy"
            )
            if _RUN_FILE.fullmatch(array_path.name) and not array_path.is_file():
                raise FileNotFoundError(f"Masker has no matching run array: {masker_path}")

    if not available:
        raise ValueError(f"No preprocessed run arrays found in {data_dir}.")
    selected = sorted(available) if selection_mode == "all" else list(requested_runs or [])
    missing = [run_id for run_id in selected if run_id not in available]
    if missing:
        raise KeyError(f"Requested runs not found: {missing}. Available runs: {sorted(available)}")
    return [(run_id, *available[run_id]) for run_id in selected]


def _standardize_component_time_courses(
    time_courses: np.ndarray,
    lengths: np.ndarray,
    run_ids: list[tuple[int, int]],
    mode: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    if int(lengths.sum()) != time_courses.shape[0]:
        raise ValueError("Lengths do not match component time courses.")
    output = np.empty(time_courses.shape, dtype=np.float32)
    means: list[np.ndarray] = []
    scales: list[np.ndarray] = []
    scaler_run_ids: list[list[int] | str] = []
    if mode == "global":
        scaler = StandardScaler()
        output[:] = scaler.fit_transform(time_courses).astype(np.float32)
        means.append(scaler.mean_.astype(np.float32))
        scales.append(scaler.scale_.astype(np.float32))
        scaler_run_ids.append("all")
    elif mode == "runwise":
        start = 0
        for run_id, length in zip(run_ids, lengths, strict=True):
            stop = start + int(length)
            scaler = StandardScaler()
            output[start:stop] = scaler.fit_transform(time_courses[start:stop]).astype(
                np.float32
            )
            means.append(scaler.mean_.astype(np.float32))
            scales.append(scaler.scale_.astype(np.float32))
            scaler_run_ids.append(list(run_id))
            start = stop
    else:
        raise ValueError(f"Unknown standardization mode: {mode}")
    return output, {
        "mode": mode,
        "run_ids": scaler_run_ids,
        "mean": np.stack(means),
        "scale": np.stack(scales),
    }


def fit_pca(
    x: np.ndarray,
    n_components: int,
    lengths: np.ndarray,
    run_ids: list[tuple[int, int]],
    standardization: str,
) -> dict[str, Any]:
    pca = PCA(n_components=n_components, random_state=0)
    scores = pca.fit_transform(x)
    time_courses_z, stats = _standardize_component_time_courses(
        scores, lengths, run_ids, standardization
    )
    evr = pca.explained_variance_ratio_.sum()
    print(f"  PCA D={n_components}: cumulative explained variance = {evr:.3f}", flush=True)
    return {
        "method": "pca",
        "n_components": n_components,
        "pca": pca,
        "standardization": stats,
        "scaler_mean": stats["mean"],
        "scaler_scale": stats["scale"],
        "time_courses_z": time_courses_z,
        "explained_variance_ratio": pca.explained_variance_ratio_.astype(np.float32),
    }


def fit_spatial_ica(
    x: np.ndarray,
    n_components: int,
    lengths: np.ndarray,
    run_ids: list[tuple[int, int]],
    standardization: str,
    *,
    iterative_svd: bool = False,
) -> dict[str, Any]:
    ica = FastICA(
        n_components=n_components,
        max_iter=2000,
        tol=1e-4,
        random_state=0,
        whiten="unit-variance",
    )
    if iterative_svd:
        n_tr, n_voxels = x.shape
        if n_components >= min(n_tr, n_voxels):
            raise ValueError("Iterative SVD requires D < min(T, V).")

        # FastICA centers each TR across voxels before its SVD. Keep that
        # centering in a LinearOperator so the full centered matrix is never
        # allocated a second time.
        mean = x.mean(axis=1, dtype=x.dtype)

        def matmat(vectors: np.ndarray) -> np.ndarray:
            return x.T @ vectors - np.sum(mean[:, None] * vectors, axis=0)

        def rmatmat(vectors: np.ndarray) -> np.ndarray:
            return x @ vectors - mean[:, None] * np.sum(vectors, axis=0)

        centered = LinearOperator(
            (n_voxels, n_tr),
            matvec=lambda vector: x.T @ vector - mean @ vector,
            rmatvec=lambda vector: x @ vector - mean * vector.sum(),
            matmat=matmat,
            rmatmat=rmatmat,
            dtype=x.dtype,
        )
        spatial_basis, singular_values, temporal_basis_t = svds(
            centered, k=n_components, solver="arpack", tol=1e-5,
            random_state=0,
        )
        order = np.argsort(singular_values)[::-1]
        singular_values = singular_values[order]
        temporal_basis = temporal_basis_t[order].T
        reduced_voxels = spatial_basis[:, order] * singular_values

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            spatial_maps = ica.fit_transform(reduced_voxels)

        # Map the fitted ICA parameters back to the original TR feature space.
        # This keeps the saved estimator and its mixing_ compatible with the
        # ordinary full-SVD ICA result and downstream reconstruction code.
        reduced_mean = ica.mean_.copy()
        ica.mixing_ = temporal_basis @ ica.mixing_
        ica.components_ = ica.components_ @ temporal_basis.T
        ica.whitening_ = ica.whitening_ @ temporal_basis.T
        ica.mean_ = mean + temporal_basis @ reduced_mean
        ica.n_features_in_ = n_tr
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            spatial_maps = ica.fit_transform(x.T)
    time_courses = ica.mixing_.copy()
    for dimension in range(n_components):
        if np.abs(spatial_maps[:, dimension].min()) > spatial_maps[:, dimension].max():
            spatial_maps[:, dimension] *= -1
            time_courses[:, dimension] *= -1
    time_courses_z, stats = _standardize_component_time_courses(
        time_courses, lengths, run_ids, standardization
    )
    print(f"  ICA D={n_components}: done", flush=True)
    return {
        "method": "ica",
        "n_components": n_components,
        "ica": ica,
        "spatial_maps": spatial_maps.astype(np.float32),
        "standardization": stats,
        "scaler_mean": stats["mean"],
        "scaler_scale": stats["scale"],
        "time_courses_z": time_courses_z,
    }


def _effective_occupancy(labels: np.ndarray, n_states: int) -> np.ndarray:
    counts = np.bincount(labels.astype(int), minlength=n_states)
    return (counts / len(labels)).astype(np.float32)


def _occupancy_by_run(
    labels: np.ndarray, n_states: int, lengths: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    rows: list[np.ndarray] = []
    start = 0
    for length in lengths:
        stop = start + int(length)
        counts = np.bincount(labels[start:stop].astype(int), minlength=n_states)
        rows.append((counts / int(length)).astype(np.float32))
        start = stop
    occupancy = np.stack(rows)
    coverage = np.count_nonzero(occupancy > 0, axis=0).astype(np.int16)
    return occupancy, coverage


def _fit_one_restart(
    time_courses_z: np.ndarray,
    lengths: np.ndarray,
    n_states: int,
    cov_type: str,
    n_iter: int,
    tol: float,
    seed: int,
) -> dict[str, Any]:
    if GaussianHMM is None:
        raise ModuleNotFoundError(
            "hmmlearn is required for fitting. Install it in the Python "
            "environment used to run this script."
        )
    model = GaussianHMM(
        n_components=n_states,
        covariance_type=cov_type,
        n_iter=n_iter,
        tol=tol,
        random_state=seed,
        init_params="stmc",
        params="stmc",
        verbose=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(time_courses_z, lengths=lengths)
    labels = model.predict(time_courses_z, lengths=lengths).astype(np.int16)
    occupancy = _effective_occupancy(labels, n_states)
    occupancy_by_run, coverage = _occupancy_by_run(labels, n_states, lengths)
    training_ll = float(model.score(time_courses_z, lengths=lengths))
    return {
        "seed": seed,
        "convergence_flag": bool(model.monitor_.converged),
        "n_iterations": int(model.monitor_.iter),
        "training_ll": training_ll,
        "training_ll_per_tr": training_ll / len(time_courses_z),
        "startprob": model.startprob_.astype(np.float32),
        "transmat": model.transmat_.astype(np.float32),
        "means": model.means_.astype(np.float32),
        "covars": model.covars_.astype(np.float32),
        "viterbi_labels": labels,
        "effective_occupancy": occupancy,
        "effective_occupancy_by_run": occupancy_by_run,
        "state_run_coverage": coverage,
        "_model": model,
    }


def _compact_restart(restart: dict[str, Any]) -> dict[str, Any]:
    """Keep CV diagnostics without retaining large sequences or parameters."""
    return {
        "seed": restart["seed"],
        "convergence_flag": restart["convergence_flag"],
        "n_iterations": restart["n_iterations"],
        "training_ll": restart["training_ll"],
        "training_ll_per_tr": restart["training_ll_per_tr"],
        "min_effective_occupancy": float(restart["effective_occupancy"].min()),
        "state_run_coverage_min": int(restart["state_run_coverage"].min()),
    }


def fit_hmm_restarts(
    time_courses_z: np.ndarray,
    lengths: np.ndarray,
    n_states: int,
    cov_type: str,
    n_restarts: int,
    n_iter: int,
    tol: float,
    base_seed: int,
    min_occupancy_trs: int,
    min_occupancy_frac: float,
    *,
    evaluation_data: np.ndarray | None = None,
    evaluation_lengths: np.ndarray | None = None,
    compute_training_posterior: bool = True,
    compact_restarts: bool = False,
) -> dict[str, Any]:
    """Fit restarts, select by training data only, and optionally score held-out data."""
    if GaussianHMM is None:
        raise ModuleNotFoundError(
            "hmmlearn is required for fitting. Install it in the Python "
            "environment used to run this script."
        )
    total_tr = time_courses_z.shape[0]
    if int(lengths.sum()) != total_tr or np.any(lengths <= 0):
        raise ValueError("HMM lengths must be positive and sum to T.")
    if (evaluation_data is None) != (evaluation_lengths is None):
        raise ValueError("evaluation_data and evaluation_lengths must be supplied together.")
    if evaluation_data is not None and (
        int(evaluation_lengths.sum()) != len(evaluation_data)
        or np.any(evaluation_lengths <= 0)
    ):
        raise ValueError("Evaluation lengths must be positive and sum to held-out T.")

    technical_min_trs = max(
        min_occupancy_trs,
        int(np.ceil(min_occupancy_frac * total_tr)),
    )
    if cov_type == "full":
        technical_min_trs = max(technical_min_trs, 2 * time_courses_z.shape[1])
    min_occ_frac = technical_min_trs / total_tr

    restarts: list[dict[str, Any]] = []
    for restart_index in range(n_restarts):
        seed = base_seed + restart_index * 1000 + n_states
        try:
            restart = _fit_one_restart(
                time_courses_z, lengths, n_states, cov_type, n_iter, tol, seed
            )
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"Restart {restart_index} (seed={seed}) failed: {exc}", stacklevel=2
            )
            continue
        restarts.append(restart)

    valid_indices = [
        index
        for index, restart in enumerate(restarts)
        if restart["convergence_flag"]
        and float(restart["effective_occupancy"].min()) >= min_occ_frac
    ]
    if not valid_indices:
        serializable = (
            [_compact_restart(restart) for restart in restarts]
            if compact_restarts
            else restarts
        )
        for restart in serializable:
            restart.pop("_model", None)
        for restart in restarts:
            restart.pop("_model", None)
        result = {
            "valid": False,
            "best_restart_idx": None,
            "restarts": serializable,
            "posterior_proba": None,
            "technical_min_occupancy_trs": technical_min_trs,
        }
        if compact_restarts or evaluation_data is not None:
            result["n_requested_restarts"] = n_restarts
            result["n_failed_restarts"] = n_restarts - len(restarts)
        return result

    best_index = max(valid_indices, key=lambda index: restarts[index]["training_ll"])
    best_model = restarts[best_index]["_model"]
    posterior: np.ndarray | None = None
    if compute_training_posterior:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, posterior = best_model.score_samples(time_courses_z, lengths=lengths)
        posterior = posterior.astype(np.float32)

    evaluation_ll: float | None = None
    if evaluation_data is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            evaluation_ll = float(
                best_model.score(evaluation_data, lengths=evaluation_lengths)
            )

    serializable = (
        [_compact_restart(restart) for restart in restarts]
        if compact_restarts
        else restarts
    )
    for restart in serializable:
        restart.pop("_model", None)
    for restart in restarts:
        restart.pop("_model", None)
    result: dict[str, Any] = {
        "valid": True,
        "best_restart_idx": best_index,
        "restarts": serializable,
        "posterior_proba": posterior,
        "technical_min_occupancy_trs": technical_min_trs,
    }
    if compact_restarts or evaluation_data is not None:
        result["n_requested_restarts"] = n_restarts
        result["n_failed_restarts"] = n_restarts - len(restarts)
    if evaluation_ll is not None:
        result["heldout_ll"] = evaluation_ll
        result["heldout_ll_per_tr"] = evaluation_ll / len(evaluation_data)
    del best_model
    gc.collect()
    return result


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mask', type=Path, nargs='+', required=True,
                        help='Binary NIfTI network or anatomical masks.')
    parser.add_argument('--runs', nargs='+', metavar='SESSION:RUN',
                        help='Optional subset of the available runs.')
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--decomp', choices=('pca', 'ica'), default='ica')
    parser.add_argument('--cov-type', choices=('diag', 'full'), default='full')
    parser.add_argument('--components', type=int, nargs='+', default=list(DEFAULT_COMPONENTS))
    parser.add_argument('--k-grid', type=int, nargs='+', default=list(DEFAULT_K_GRID))
    parser.add_argument('--n-restarts', type=int, default=10)
    parser.add_argument('--n-iter', type=int, default=500)
    parser.add_argument('--tol', type=float, default=1e-4)
    parser.add_argument('--min-occupancy-trs', type=int, default=DEFAULT_MIN_OCCUPANCY_TRS)
    parser.add_argument('--min-occupancy-frac', type=float, default=DEFAULT_MIN_OCCUPANCY_FRAC)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if min(args.n_restarts, args.n_iter, args.n_jobs, args.min_occupancy_trs) < 1:
        parser.error('Restart, iteration, job and occupancy counts must be positive.')
    if not np.isfinite(args.tol) or args.tol <= 0 or not 0 <= args.min_occupancy_frac < 1:
        parser.error('Require finite tol > 0 and 0 <= min-occupancy-frac < 1.')
    if not 0 <= args.seed < 2**31 - 1000000:
        parser.error('Seed must be a nonnegative integer below 2**31 - 1000000.')
    return args


def choose_runs(args):
    files = select_run_files(args.data_dir, 'all', None)
    available = {entry[0]: entry for entry in files}
    if args.runs:
        selected = [parse_run_spec(value) for value in args.runs]
        if len(set(selected)) != len(selected):
            raise ValueError('Duplicate --runs entries.')
        missing = set(selected) - available.keys()
        if missing:
            raise ValueError(f'Requested runs not found: {sorted(missing)}')
    else:
        selected = list(available)
    if not selected:
        raise ValueError('No runs remain after selection.')
    return [available[run_id] for run_id in sorted(selected)]


def resolve_masks(args):
    images = [nib.load(path) for path in args.mask]
    return images, {'mask_checksums': [sha256(path) for path in args.mask]}


class MaskedInputs:
    """Plan spatial coverage first; read only retained signal columns for fitting."""

    def __init__(self, args, files, images, provenance):
        self.files = files
        self.provenance = provenance
        self.plans = []
        reference = None
        common = None
        for run_id, array_path, masker_path in files:
            masker = joblib.load(masker_path)
            image = masker.mask_img_
            if isinstance(image, (str, Path)):
                image = nib.load(image)
            values = np.asarray(image.dataobj)
            if values.ndim != 3 or not np.isfinite(values).all() or not np.isin(values, (0, 1)).all():
                raise ValueError(f'{run_id}: invalid fitted extraction mask.')
            mask = values > 0
            if reference is None:
                reference = (mask.shape, image.affine)
                target = np.zeros(mask.shape, dtype=bool)
                for source in images:
                    data = np.asarray(source.dataobj)
                    if data.ndim != 3 or not np.isfinite(data).all() or not np.isin(data, (0, 1)).all():
                        raise ValueError('Selected masks must be finite binary 3D images.')
                    if source.shape != mask.shape or not np.allclose(source.affine, image.affine, rtol=0, atol=1e-5):
                        source = resample_from_to(source, reference, order=0)
                    target |= np.asarray(source.dataobj) > 0
                self.target = target
                common = target.copy()
            elif mask.shape != reference[0] or not np.allclose(image.affine, reference[1], rtol=0, atol=1e-5):
                raise ValueError(f'{run_id}: run grids differ; align runs before fitting.')
            flat = np.flatnonzero(mask.ravel())
            array = np.load(array_path, mmap_mode='r', allow_pickle=False)
            if array.ndim != 2 or array.shape[0] < 2 or array.shape[1] != len(flat):
                raise ValueError(f'{run_id}: array dimensions do not match fitted masker.')
            missing = int((self.target & ~mask).sum())
            print(f'S{run_id[0]}R{run_id[1]}: {len(array)} TR; missing mask voxels={missing}', flush=True)
            self.plans.append({'run_id': run_id, 'path': array_path, 'flat': flat,
                               'n_tr': len(array), 'missing_mask_voxels': missing})
            common &= mask
        self.shape, self.affine = reference
        self.common = np.flatnonzero(common.ravel())
        if len(self.common) < 10:
            raise ValueError('Fewer than 10 common mask voxels remain.')
        for plan in self.plans:
            plan['columns'] = np.searchsorted(plan['flat'], self.common)
        print(f'Mask coverage: {int(self.target.sum()):,} requested -> '
              f'{len(self.common):,} common voxels across {len(files)} runs (before signal QC).', flush=True)

    def __call__(self, dataset_path, selection_mode, requested_runs, space):
        valid = np.ones(len(self.common), dtype=bool)
        per_run = []
        for plan in self.plans:
            array = np.load(plan['path'], mmap_mode='r', allow_pickle=False)
            nonfinite = constant = 0
            for start in range(0, len(valid), 4096):
                stop = min(start + 4096, len(valid))
                values = np.asarray(array[:, plan['columns'][start:stop]], dtype=np.float32)
                finite = np.isfinite(values).all(axis=0)
                variable = np.zeros(len(finite), dtype=bool)
                variable[finite] = values[:, finite].std(axis=0, ddof=1, dtype=np.float64) > 1e-8
                valid[start:stop] &= finite & variable
                nonfinite += int((~finite).sum())
                constant += int((finite & ~variable).sum())
            per_run.append({'session': plan['run_id'][0], 'run': plan['run_id'][1],
                            'n_tr': plan['n_tr'], 'missing_mask_voxels': plan['missing_mask_voxels'],
                            'n_nonfinite_voxels': nonfinite, 'n_near_constant_voxels': constant})
        if valid.sum() < 10:
            raise ValueError('Fewer than 10 voxels survive signal QC in every included run.')
        lengths = np.array([plan['n_tr'] for plan in self.plans], dtype=np.int64)
        x = np.empty((int(lengths.sum()), int(valid.sum())), dtype=np.float32)
        offset = 0
        for plan in self.plans:
            array = np.load(plan['path'], mmap_mode='r', allow_pickle=False)
            columns = plan['columns'][valid]
            for start in range(0, len(columns), 4096):
                stop = min(start + 4096, len(columns))
                x[offset:offset + plan['n_tr'], start:stop] = array[:, columns[start:stop]]
            offset += plan['n_tr']
        ids = [plan['run_id'] for plan in self.plans]
        qc = {'n_tr': len(x), 'n_runs': len(ids), 'run_ids': [list(v) for v in ids],
              'run_lengths': lengths.tolist(), 'n_mask_voxels': int(self.target.sum()),
              'n_voxels_before_qc': len(valid), 'n_voxels_after_qc': int(valid.sum()),
              'n_voxels_removed': int((~valid).sum()), 'per_run': per_run,
              'voxel_alignment': 'selected_mask_intersect_included_run_coverage'}
        metadata = {'alignment': qc['voxel_alignment'], 'base_mask_shape': self.shape,
                    'base_mask_affine': self.affine, 'base_mask_flat_indices': self.common.astype(np.int32),
                    'valid_voxel_columns': np.flatnonzero(valid).astype(np.int32),
                    'mask_definition': self.provenance}
        return x, lengths, ids, qc, metadata


def resolve_model_pairs(args):
    components = sorted(set(args.components))
    states = sorted(set(args.k_grid))
    if not components or min(components) < 1:
        raise ValueError('All D values must be positive.')
    if not states or min(states) < 1:
        raise ValueError('All K values must be positive.')
    return [(d, k) for d in components for k in states]


def result_filename(decomp, cov_type):
    return f'hmm_results_{"full_" if cov_type == "full" else ""}{decomp}.pkl'


def _fit_hmm_job(courses, lengths, n_states, fit_kwargs):
    """One D/K job, used identically by sequential and spawned workers."""
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        result = fit_hmm_restarts(courses, lengths, n_states, **fit_kwargs)
    return result, time.perf_counter() - started


def run_fitting(args, inputs, files, model_pairs):
    """Fit and resume the complete D/K grid without any legacy code imports.

    Keep the previous result/checkpoint schema so existing runs can resume.
    """
    run_ids = [run_id for run_id, _, _ in files]
    components = sorted({d for d, _ in model_pairs})
    config = {
        'space': 'whole_brain', 'selection_mode': 'subset',
        'requested_runs': [list(v) for v in run_ids],
        'decomp': args.decomp, 'standardization': 'runwise', 'cov_type': args.cov_type,
        'components': components, 'k_grid': sorted({k for _, k in model_pairs}),
        'model_pairs': [list(v) for v in model_pairs],
        'n_restarts': args.n_restarts, 'n_iter': args.n_iter, 'tol': args.tol,
        'min_occupancy_trs': args.min_occupancy_trs,
        'min_occupancy_frac': args.min_occupancy_frac, 'seed': args.seed,
        'candidates_file': None, 'entry_point': 'fit_gaussian_HMM.py',
        'mask_definition': inputs.provenance,
        'coverage_policy': 'selected_mask_intersect_included_run_coverage',
        'input_checksums': [sha256(path) for _, array, masker in files
                            for path in (array, masker)],
    }
    output_path = args.output_dir / result_filename(args.decomp, args.cov_type)
    checkpoint = None if args.overwrite else load_checkpoint(output_path)
    if checkpoint is not None:
        mismatch = {key: (checkpoint.get('config', {}).get(key), value)
                    for key, value in config.items()
                    if checkpoint.get('config', {}).get(key) != value}
        if mismatch:
            raise ValueError(f'Checkpoint config mismatch: {mismatch}. Use --overwrite to refit.')
        if checkpoint.get('status') == 'complete':
            print(f'Complete results already exist: {output_path}', flush=True)
            return 0
        print(f'Resuming from checkpoint: {output_path}', flush=True)
    x, lengths, ids, qc, metadata = inputs(None, None, None, None)
    total_tr, n_voxels = x.shape
    if max(components) > min(total_tr, n_voxels):
        raise ValueError(f'D must be <= min(T, V)={min(total_tr, n_voxels)} after signal QC.')
    if max(k for _, k in model_pairs) >= total_tr:
        raise ValueError(f'K must be < T={total_tr}.')
    resolved = {'run_ids': [list(v) for v in ids], 'run_lengths': lengths.tolist()}
    if checkpoint is None:
        config.update(resolved)
        checkpoint = {
            'schema_version': 2, 'status': 'in_progress', 'config': config,
            'qc': qc, 'data_metadata': metadata,
            'versions': {'python': sys.version.split()[0], 'numpy': np.__version__,
                         'hmmlearn': package_version('hmmlearn'),
                         'scikit-learn': package_version('scikit-learn')},
            'decomp_results': {}, 'hmm_results': {},
        }
    else:
        for key, value in resolved.items():
            if checkpoint['config'].get(key) != value:
                raise ValueError(f'Checkpoint resolved-data mismatch: {key}.')
    for dimension in components:
        if dimension in checkpoint['decomp_results']:
            continue
        print(f'Fitting {args.decomp.upper()} D={dimension}', flush=True)
        if args.decomp == 'pca':
            decomposition = fit_pca(x, dimension, lengths, ids, 'runwise')
        else:
            decomposition = fit_spatial_ica(
                x, dimension, lengths, ids, 'runwise',
                iterative_svd=x.size > np.iinfo(np.int32).max)
        checkpoint['decomp_results'][dimension] = decomposition
        atomic_pickle_dump(checkpoint, output_path)
    del x
    gc.collect()
    fit_kwargs = {
        'cov_type': args.cov_type, 'n_restarts': args.n_restarts,
        'n_iter': args.n_iter, 'tol': args.tol, 'base_seed': args.seed,
        'min_occupancy_trs': args.min_occupancy_trs,
        'min_occupancy_frac': args.min_occupancy_frac,
    }
    pending = []
    for dimension, n_states in model_pairs:
        key = (dimension, n_states)
        if key in checkpoint['hmm_results']:
            continue
        if args.cov_type == 'full' and total_tr < n_states * (2 * dimension):
            checkpoint['hmm_results'][key] = {
                'valid': False, 'skipped': True,
                'skip_reason': f'T={total_tr} cannot give all K={n_states} states the full-covariance floor 2D={2 * dimension}.',
                'best_restart_idx': None, 'restarts': [], 'posterior_proba': None,
                'technical_min_occupancy_trs': max(args.min_occupancy_trs,
                    int(np.ceil(args.min_occupancy_frac * total_tr)), 2 * dimension),
            }
            atomic_pickle_dump(checkpoint, output_path)
        else:
            pending.append(key)

    def store(key, result, elapsed, progress):
        checkpoint['hmm_results'][key] = result
        atomic_pickle_dump(checkpoint, output_path)
        progress.update(1)
        tqdm.write(f'D={key[0]} K={key[1]}: {"valid" if result["valid"] else "INVALID"}, {elapsed:.1f}s')

    with tqdm(total=len(model_pairs), initial=len(model_pairs) - len(pending), desc='(D, K) pairs') as progress:
        if args.n_jobs == 1:
            for key in pending:
                result, elapsed = _fit_hmm_job(
                    checkpoint['decomp_results'][key[0]]['time_courses_z'], lengths, key[1], fit_kwargs)
                store(key, result, elapsed, progress)
        else:
            with ProcessPoolExecutor(max_workers=args.n_jobs, mp_context=get_context('spawn')) as executor:
                futures = {executor.submit(_fit_hmm_job,
                    checkpoint['decomp_results'][d]['time_courses_z'], lengths, k, fit_kwargs): (d, k)
                    for d, k in pending}
                for future in as_completed(futures):
                    result, elapsed = future.result()
                    store(futures[future], result, elapsed, progress)
    checkpoint['status'] = 'complete'
    atomic_pickle_dump(checkpoint, output_path)
    print(f'Results: {output_path}', flush=True)
    return 0


def main(argv=None):
    args = parse_args(argv)
    model_pairs = resolve_model_pairs(args)
    files = choose_runs(args)
    images, provenance = resolve_masks(args)
    inputs = MaskedInputs(args, files, images, provenance)
    if args.dry_run:
        print('Dry run complete; signal QC and HMM fitting were not executed.')
        return 0
    if max(args.components) > min(sum(plan['n_tr'] for plan in inputs.plans), len(inputs.common)):
        raise ValueError('D exceeds the available TR or common-voxel count.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return run_fitting(args, inputs, files, model_pairs)


if __name__ == '__main__':
    raise SystemExit(main())
