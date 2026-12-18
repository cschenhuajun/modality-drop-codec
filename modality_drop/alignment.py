"""Alignment between the inverse-depth prior and metric depth."""
from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Iterable

import numpy as np


# d_max: valid-depth limit (Sec. IV); the affine base is floored at 1/d_max in inverse depth (Eq. (3)).
D_MAX_M = 15.0


@dataclass(frozen=True)
class AlignmentParameters:
    scale: float
    shift: float


@dataclass
class AlignmentSufficientStatistics:
    count: int = 0
    sum_x: float = 0.0
    sum_y: float = 0.0
    sum_xx: float = 0.0
    sum_xy: float = 0.0

    def update(
        self,
        predicted_disparity: np.ndarray,
        ground_truth_depth: np.ndarray,
        *,
        dmax_m: float,
    ) -> None:
        if not np.isfinite(dmax_m) or dmax_m <= 0.0:
            raise RuntimeError("alignment dmax_m must be finite and positive")
        predicted = np.asarray(predicted_disparity, dtype=np.float64).squeeze()
        ground_truth = np.asarray(ground_truth_depth, dtype=np.float64).squeeze()
        if predicted.shape != ground_truth.shape:
            raise RuntimeError(
                f"alignment shape mismatch: pred={predicted.shape} gt={ground_truth.shape}"
            )
        valid = (
            np.isfinite(ground_truth)
            & (ground_truth > 0.0)
            & (ground_truth < dmax_m)
        )
        if not np.any(valid):
            return
        x = predicted[valid]
        if not np.all(np.isfinite(x)):
            raise RuntimeError("predicted disparity is non-finite on the valid depth mask")
        y = 1.0 / ground_truth[valid]
        self.count += int(x.size)
        self.sum_x += float(x.sum())
        self.sum_y += float(y.sum())
        self.sum_xx += float(np.dot(x, x))
        self.sum_xy += float(np.dot(x, y))

    def fit(self, degrees_of_freedom: int) -> AlignmentParameters:
        if self.count == 0:
            raise RuntimeError("cannot fit alignment without valid pixels")
        if degrees_of_freedom == 1:
            if self.sum_xx <= 0.0:
                raise RuntimeError("cannot fit scale-only alignment: singular prediction")
            scale = self.sum_xy / self.sum_xx
            shift = 0.0
        elif degrees_of_freedom == 2:
            denominator = self.count * self.sum_xx - self.sum_x * self.sum_x
            if abs(denominator) < 1e-12:
                raise RuntimeError("cannot fit affine alignment: singular prediction")
            scale = (
                self.count * self.sum_xy - self.sum_x * self.sum_y
            ) / denominator
            shift = (self.sum_y - scale * self.sum_x) / self.count
        else:
            raise RuntimeError("alignment degrees_of_freedom must be 1 or 2")
        with np.errstate(over="ignore", invalid="ignore"):
            scale_float32 = float(np.float32(scale))
            shift_float32 = float(np.float32(shift))
        if not np.isfinite(scale_float32) or not np.isfinite(shift_float32):
            raise RuntimeError("alignment parameters are non-finite after float32 quantization")
        return AlignmentParameters(scale=scale_float32, shift=shift_float32)


def fit_alignment(
    frames: Iterable[tuple[np.ndarray, np.ndarray]],
    *,
    dmax_m: float,
    degrees_of_freedom: int,
) -> AlignmentParameters:
    statistics = AlignmentSufficientStatistics()
    for predicted_disparity, ground_truth_depth in frames:
        statistics.update(predicted_disparity, ground_truth_depth, dmax_m=dmax_m)
    return statistics.fit(degrees_of_freedom)


def encode_parameters(
    parameters: Iterable[AlignmentParameters], *, degrees_of_freedom: int
) -> bytes:
    parameters = list(parameters)
    if not parameters:
        raise RuntimeError("cannot encode an empty alignment parameter list")
    values = []
    for item in parameters:
        if not np.isfinite(item.scale) or not np.isfinite(item.shift):
            raise RuntimeError("cannot encode non-finite alignment parameters")
        if degrees_of_freedom == 1:
            if item.shift != 0.0:
                raise RuntimeError("scale-only alignment must have a zero shift")
            values.append(item.scale)
        elif degrees_of_freedom == 2:
            values.extend((item.scale, item.shift))
        else:
            raise RuntimeError("alignment degrees_of_freedom must be 1 or 2")
    return struct.pack("<" + "f" * len(values), *values)


def decode_parameters(
    payload: bytes, *, degrees_of_freedom: int, parameter_count: int
) -> list[AlignmentParameters]:
    if parameter_count <= 0:
        raise RuntimeError("alignment parameter_count must be positive")
    if degrees_of_freedom not in {1, 2}:
        raise RuntimeError("alignment degrees_of_freedom must be 1 or 2")
    value_count = degrees_of_freedom * parameter_count
    expected_bytes = 4 * value_count
    if len(payload) != expected_bytes:
        raise RuntimeError(
            f"alignment payload length differs: {len(payload)} != {expected_bytes}"
        )
    values = struct.unpack("<" + "f" * value_count, payload)
    if not all(np.isfinite(value) for value in values):
        raise RuntimeError("decoded alignment parameters are non-finite")
    if degrees_of_freedom == 1:
        return [AlignmentParameters(scale=value, shift=0.0) for value in values]
    return [
        AlignmentParameters(scale=values[index], shift=values[index + 1])
        for index in range(0, len(values), 2)
    ]


def reconstruct_depth(
    predicted_disparity: np.ndarray,
    parameters: AlignmentParameters,
    *,
    epsilon: float = 1.0 / D_MAX_M,
) -> np.ndarray:
    if not np.isfinite(epsilon) or epsilon <= 0.0:
        raise RuntimeError("alignment epsilon must be finite and positive")
    if not np.isfinite(parameters.scale) or not np.isfinite(parameters.shift):
        raise RuntimeError("alignment parameters must be finite")
    predicted = np.asarray(predicted_disparity, dtype=np.float64).squeeze()
    if not np.all(np.isfinite(predicted)):
        raise RuntimeError("predicted disparity must be finite for reconstruction")
    inverse_depth = parameters.scale * predicted + parameters.shift
    return 1.0 / np.clip(inverse_depth, epsilon, None)


def metric_depth_to_inverse_depth(
    metric_depth: np.ndarray, *, epsilon: float = 1e-3
) -> np.ndarray:
    """Convert a metric-depth prior to the shared inverse-depth alignment space."""
    if not np.isfinite(epsilon) or epsilon <= 0.0:
        raise RuntimeError("metric-depth epsilon must be finite and positive")
    depth = np.asarray(metric_depth, dtype=np.float64).squeeze()
    if not np.all(np.isfinite(depth)):
        raise RuntimeError("metric-depth prediction must be finite")
    if np.any(depth < 0.0):
        raise RuntimeError("metric-depth prediction must be non-negative")
    return 1.0 / np.clip(depth, epsilon, None)


def frame_windows(frame_count: int, window_size: int) -> list[range]:
    if frame_count <= 0 or window_size <= 0:
        raise RuntimeError("frame_count and window_size must be positive")
    return [
        range(start, min(start + window_size, frame_count))
        for start in range(0, frame_count, window_size)
    ]
