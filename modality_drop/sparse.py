from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import numpy as np
SELECTION_OBJECTIVES = ("absrel", "rmse_m", "delta_lt_1_25")

@dataclass(frozen=True)
class SparseAtom:
    index: int
    y_slice: slice
    x_slice: slice
    weights: np.ndarray


@dataclass(frozen=True)
class SparseSelection:
    reconstruction: np.ndarray
    records: list[tuple[int, int]]


def _axis_nodes(length: int, spacing: int) -> list[int]:
    nodes = list(range(0, length, spacing))
    if nodes[-1] != length - 1:
        nodes.append(length - 1)
    return nodes


def _linear_axis_atom(nodes: list[int], index: int) -> tuple[slice, np.ndarray]:
    center = nodes[index]
    start = nodes[index - 1] if index else center
    stop_inclusive = nodes[index + 1] if index + 1 < len(nodes) else center
    coordinates = np.arange(start, stop_inclusive + 1, dtype=np.float64)
    values = np.ones_like(coordinates)
    left = coordinates < center
    right = coordinates > center
    if np.any(left):
        values[left] = (coordinates[left] - start) / (center - start)
    if np.any(right):
        values[right] = (stop_inclusive - coordinates[right]) / (stop_inclusive - center)
    return slice(start, stop_inclusive + 1), values


def build_dictionary(
    shape: tuple[int, int], variant: str, *, tile: int = 64
) -> list[SparseAtom]:
    if len(shape) != 2 or min(shape) <= 0:
        raise RuntimeError(f"invalid sparse frame shape: {shape}")
    atoms: list[SparseAtom] = []
    height, width = shape
    if variant == "bilinear_lattice":
        y_nodes = _axis_nodes(height, tile)
        x_nodes = _axis_nodes(width, tile)
        for y_index in range(len(y_nodes)):
            y_slice, y_weights = _linear_axis_atom(y_nodes, y_index)
            for x_index in range(len(x_nodes)):
                x_slice, x_weights = _linear_axis_atom(x_nodes, x_index)
                weights = np.outer(y_weights, x_weights)
                atoms.append(SparseAtom(len(atoms), y_slice, x_slice, weights))
    else:
        raise RuntimeError(f"unknown sparse dictionary variant: {variant}")
    if not atoms or len(atoms) > 255:
        raise RuntimeError(
            f"sparse dictionary {variant} has unsupported basis count {len(atoms)}"
        )
    return atoms


def _quantized_absrel_coefficient(
    ground_truth: np.ndarray,
    residual: np.ndarray,
    valid: np.ndarray,
    atom: SparseAtom,
    weighted_median: Callable[[np.ndarray, np.ndarray], float],
    qstep_m: float,
) -> tuple[int, float]:
    local_valid = valid[atom.y_slice, atom.x_slice]
    active = local_valid & (atom.weights > 1e-12)
    if int(np.sum(active)) < 32:
        return 0, 0.0
    weights = atom.weights[active]
    local_ground_truth = ground_truth[atom.y_slice, atom.x_slice][active]
    local_residual = residual[atom.y_slice, atom.x_slice][active]
    coefficient = weighted_median(
        local_residual / weights,
        weights / local_ground_truth,
    )
    quantized = int(np.clip(np.round(coefficient / qstep_m), -32768, 32767))
    decoded = quantized * qstep_m
    before = float(np.sum(np.abs(local_residual) / local_ground_truth))
    after = float(
        np.sum(np.abs(local_residual - decoded * weights) / local_ground_truth)
    )
    return quantized, before - after


def _quantized_rmse_coefficient(
    ground_truth: np.ndarray,
    residual: np.ndarray,
    valid: np.ndarray,
    atom: SparseAtom,
    qstep_m: float,
) -> tuple[int, float]:
    local_valid = valid[atom.y_slice, atom.x_slice]
    active = local_valid & (atom.weights > 1e-12)
    if int(np.sum(active)) < 32:
        return 0, 0.0
    weights = atom.weights[active]
    local_residual = residual[atom.y_slice, atom.x_slice][active]
    denominator = float(np.sum(weights**2))
    if denominator <= 0.0:
        return 0, 0.0
    coefficient = float(np.sum(weights * local_residual) / denominator)
    quantized = int(np.clip(np.round(coefficient / qstep_m), -32768, 32767))
    decoded = quantized * qstep_m
    before = float(np.sum(local_residual**2))
    after = float(np.sum((local_residual - decoded * weights) ** 2))
    return quantized, before - after


def _quantized_delta_coefficient(
    ground_truth: np.ndarray,
    residual: np.ndarray,
    valid: np.ndarray,
    atom: SparseAtom,
    qstep_m: float,
    *,
    threshold: float = 1.25,
) -> tuple[int, float]:
    """Return the quantized coefficient maximizing strict delta accuracy.

    Each valid pixel induces an integer interval of coefficients for which
    ``max(pred/gt, gt/pred) < threshold``.  The best int16 coefficient is the
    point covered by the most intervals; ties prefer the smallest magnitude
    and then the smaller signed value.
    """
    local_valid = valid[atom.y_slice, atom.x_slice]
    active = local_valid & (atom.weights > 1e-12)
    if int(np.sum(active)) < 32:
        return 0, 0.0
    weights = atom.weights[active]
    local_ground_truth = ground_truth[atom.y_slice, atom.x_slice][active]
    local_residual = residual[atom.y_slice, atom.x_slice][active]
    local_baseline = local_ground_truth - local_residual
    lower = (local_ground_truth / threshold - local_baseline) / weights
    upper = (local_ground_truth * threshold - local_baseline) / weights
    lower_quantized = np.floor(lower / qstep_m).astype(np.int64) + 1
    upper_quantized = np.ceil(upper / qstep_m).astype(np.int64) - 1
    lower_quantized = np.clip(lower_quantized, -32768, 32767)
    upper_quantized = np.clip(upper_quantized, -32768, 32767)
    feasible = lower_quantized <= upper_quantized
    if not np.any(feasible):
        return 0, 0.0
    lower_quantized = np.sort(lower_quantized[feasible])
    upper_quantized = np.sort(upper_quantized[feasible])
    candidates = np.unique(
        np.concatenate((lower_quantized, upper_quantized, np.asarray([0])))
    )
    coverage = (
        np.searchsorted(lower_quantized, candidates, side="right")
        - np.searchsorted(upper_quantized, candidates, side="left")
    )
    best_coverage = int(np.max(coverage))
    best_candidates = candidates[coverage == best_coverage]
    order = np.lexsort((best_candidates, np.abs(best_candidates)))
    quantized = int(best_candidates[order[0]])
    zero_index = int(np.searchsorted(candidates, 0))
    before = int(coverage[zero_index])
    return quantized, float(best_coverage - before)


def quantized_sparse_coefficient(
    ground_truth: np.ndarray,
    residual: np.ndarray,
    valid: np.ndarray,
    atom: SparseAtom,
    *,
    objective: str,
    weighted_median: Callable[[np.ndarray, np.ndarray], float],
    qstep_m: float,
) -> tuple[int, float]:
    if objective == "absrel":
        return _quantized_absrel_coefficient(
            ground_truth,
            residual,
            valid,
            atom,
            weighted_median,
            qstep_m,
        )
    if objective == "rmse_m":
        return _quantized_rmse_coefficient(
            ground_truth, residual, valid, atom, qstep_m
        )
    if objective == "delta_lt_1_25":
        return _quantized_delta_coefficient(
            ground_truth, residual, valid, atom, qstep_m
        )
    raise RuntimeError(f"unknown sparse selection objective: {objective}")


def eligible_sparse_indices(
    valid: np.ndarray,
    atoms: list[SparseAtom],
    *,
    minimum_active_pixels: int = 32,
) -> list[int]:
    valid = np.asarray(valid, dtype=bool)
    if minimum_active_pixels <= 0:
        raise RuntimeError("minimum active sparse pixels must be positive")
    return [
        atom.index
        for atom in atoms
        if int(
            np.sum(
                valid[atom.y_slice, atom.x_slice]
                & (atom.weights > 1e-12)
            )
        )
        >= minimum_active_pixels
    ]


def select_sparse_correction(
    ground_truth: np.ndarray,
    baseline: np.ndarray,
    valid: np.ndarray,
    atoms: list[SparseAtom],
    k: int,
    *,
    weighted_median: Callable[[np.ndarray, np.ndarray], float],
    qstep_m: float = 0.01,
    coordinate_passes: int = 0,
    proposals: list[tuple[float, int, int]] | None = None,
    objective: str = "absrel",
    support_indices: list[int] | None = None,
    keep_zero_records: bool = False,
) -> SparseSelection:
    if k < 0:
        raise RuntimeError("sparse K must be non-negative")
    if coordinate_passes < 0:
        raise RuntimeError("coordinate_passes must be non-negative")
    baseline = np.asarray(baseline, dtype=np.float64)
    ground_truth = np.asarray(ground_truth, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if baseline.shape != ground_truth.shape or valid.shape != ground_truth.shape:
        raise RuntimeError("sparse selection inputs have inconsistent shapes")
    if objective not in SELECTION_OBJECTIVES:
        raise RuntimeError(f"unknown sparse selection objective: {objective}")
    if proposals is not None and support_indices is not None:
        raise RuntimeError("sparse proposals and fixed support are mutually exclusive")
    if proposals is None and support_indices is None:
        proposals = rank_sparse_proposals(
            ground_truth,
            baseline,
            valid,
            atoms,
            weighted_median=weighted_median,
            qstep_m=qstep_m,
            objective=objective,
        )
    if support_indices is None:
        selected = {
            basis_index: quantized
            for _, basis_index, quantized in proposals[:k]
        }
    else:
        if len(support_indices) != len(set(support_indices)):
            raise RuntimeError("fixed sparse support contains duplicates")
        if len(support_indices) > k:
            raise RuntimeError("fixed sparse support exceeds K")
        residual = ground_truth - baseline
        selected = {}
        for basis_index in support_indices:
            if basis_index < 0 or basis_index >= len(atoms):
                raise RuntimeError(f"sparse basis index out of range: {basis_index}")
            quantized, _ = quantized_sparse_coefficient(
                ground_truth,
                residual,
                valid,
                atoms[basis_index],
                objective=objective,
                weighted_median=weighted_median,
                qstep_m=qstep_m,
            )
            selected[basis_index] = quantized
    reconstruction = baseline.copy()
    for basis_index, quantized in selected.items():
        atom = atoms[basis_index]
        reconstruction[atom.y_slice, atom.x_slice] += (
            quantized * qstep_m * atom.weights
        )

    for _ in range(coordinate_passes):
        for basis_index in sorted(selected):
            atom = atoms[basis_index]
            old_quantized = selected[basis_index]
            reconstruction[atom.y_slice, atom.x_slice] -= (
                old_quantized * qstep_m * atom.weights
            )
            coordinate_residual = ground_truth - reconstruction
            quantized, _ = quantized_sparse_coefficient(
                ground_truth,
                coordinate_residual,
                valid,
                atom,
                objective=objective,
                weighted_median=weighted_median,
                qstep_m=qstep_m,
            )
            selected[basis_index] = quantized
            reconstruction[atom.y_slice, atom.x_slice] += (
                quantized * qstep_m * atom.weights
            )

    records = [
        (basis_index, quantized)
        for basis_index, quantized in sorted(selected.items())
        if keep_zero_records or quantized != 0
    ]
    decoded = reconstruct_from_records(baseline, atoms, records, qstep_m=qstep_m)
    return SparseSelection(reconstruction=decoded, records=records)


def rank_sparse_proposals(
    ground_truth: np.ndarray,
    baseline: np.ndarray,
    valid: np.ndarray,
    atoms: list[SparseAtom],
    *,
    weighted_median: Callable[[np.ndarray, np.ndarray], float],
    qstep_m: float = 0.01,
    objective: str = "absrel",
) -> list[tuple[float, int, int]]:
    ground_truth = np.asarray(ground_truth, dtype=np.float64)
    baseline = np.asarray(baseline, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if baseline.shape != ground_truth.shape or valid.shape != ground_truth.shape:
        raise RuntimeError("sparse proposal inputs have inconsistent shapes")
    residual = ground_truth - baseline
    proposals: list[tuple[float, int, int]] = []
    for atom in atoms:
        quantized, gain = quantized_sparse_coefficient(
            ground_truth,
            residual,
            valid,
            atom,
            objective=objective,
            weighted_median=weighted_median,
            qstep_m=qstep_m,
        )
        if gain > 0.0 and quantized != 0:
            proposals.append((gain, atom.index, quantized))
    proposals.sort(reverse=True, key=lambda item: (item[0], -item[1]))
    return proposals


def reconstruct_from_records(
    baseline: np.ndarray,
    atoms: list[SparseAtom],
    records: list[tuple[int, int]],
    *,
    qstep_m: float = 0.01,
) -> np.ndarray:
    reconstruction = np.asarray(baseline, dtype=np.float64).copy()
    seen: set[int] = set()
    for basis_index, quantized in records:
        if basis_index in seen:
            raise RuntimeError(f"duplicate sparse basis index: {basis_index}")
        if basis_index < 0 or basis_index >= len(atoms):
            raise RuntimeError(f"sparse basis index out of range: {basis_index}")
        if quantized < -32768 or quantized > 32767:
            raise RuntimeError(f"sparse coefficient out of int16 range: {quantized}")
        seen.add(basis_index)
        atom = atoms[basis_index]
        reconstruction[atom.y_slice, atom.x_slice] += (
            quantized * qstep_m * atom.weights
        )
    return reconstruction
