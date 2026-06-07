"""Tapping motion and lock-in/Fourier demodulation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np


SignalFn = Callable[[np.ndarray], np.ndarray]
HarmonicValue = complex | np.ndarray


@dataclass(frozen=True)
class DemodulationResult:
    """Complex harmonic amplitudes from one tapping period."""

    orders: tuple[int, ...]
    harmonics: dict[int, HarmonicValue]
    time: np.ndarray
    z: np.ndarray
    signal: np.ndarray

    def __getitem__(self, order: int) -> HarmonicValue:
        return self.harmonics[order]


def tapping_z(
    z_min: float,
    amplitude: float,
    time: np.ndarray,
    phase: float = 0.0,
) -> np.ndarray:
    """Cosine tapping trajectory with minimum gap ``z_min``.

    z(t) = z_min + amplitude * (1 + cos(t + phase))
    """

    if z_min < 0:
        raise ValueError("z_min must be non-negative")
    if amplitude < 0:
        raise ValueError("amplitude must be non-negative")
    return z_min + amplitude * (1 + np.cos(time + phase))


def demodulate_tapping(
    signal_fn: SignalFn,
    *,
    z_min: float,
    amplitude: float,
    orders: Iterable[int] = (1, 2, 3, 4),
    num_time_samples: int = 2048,
    tapping_phase: float = 0.0,
) -> DemodulationResult:
    """Sample one tapping period and compute complex Fourier harmonics.

    Harmonics are normalized as ``mean(signal * exp(-i*n*t))``.
    """

    orders_tuple = tuple(int(order) for order in orders)
    if any(order < 0 for order in orders_tuple):
        raise ValueError("orders must be non-negative")
    if num_time_samples < 8:
        raise ValueError("num_time_samples must be at least 8")

    time = np.linspace(0, 2 * np.pi, num_time_samples, endpoint=False)
    z = tapping_z(z_min, amplitude, time, phase=tapping_phase)
    signal = np.asarray(signal_fn(z), dtype=complex)
    if signal.shape != z.shape:
        raise ValueError("signal_fn must return an array with the same shape as z")

    harmonics = {
        order: complex(np.mean(signal * np.exp(-1j * order * time)))
        for order in orders_tuple
    }
    return DemodulationResult(
        orders=orders_tuple,
        harmonics=harmonics,
        time=time,
        z=z,
        signal=signal,
    )


def demodulate_tapping_batched(
    signal_fn: SignalFn,
    *,
    z_min: float,
    amplitude: float,
    orders: Iterable[int] = (1, 2, 3, 4),
    num_time_samples: int = 2048,
    tapping_phase: float = 0.0,
) -> DemodulationResult:
    """Compute Fourier harmonics for signals with leading batch axes.

    The last axis of ``signal_fn(z)`` is interpreted as one tapping period. Any
    leading axes are preserved in the returned harmonic arrays.
    """

    orders_tuple = tuple(int(order) for order in orders)
    if any(order < 0 for order in orders_tuple):
        raise ValueError("orders must be non-negative")
    if num_time_samples < 8:
        raise ValueError("num_time_samples must be at least 8")

    time = np.linspace(0, 2 * np.pi, num_time_samples, endpoint=False)
    z = tapping_z(z_min, amplitude, time, phase=tapping_phase)
    signal = np.asarray(signal_fn(z), dtype=complex)
    if signal.ndim == 0 or signal.shape[-1] != z.size:
        raise ValueError("signal_fn must return an array whose last axis matches z")

    harmonics: dict[int, HarmonicValue] = {}
    for order in orders_tuple:
        value = np.mean(signal * np.exp(-1j * order * time), axis=-1)
        value_array = np.asarray(value)
        harmonics[order] = complex(value_array.item()) if value_array.shape == () else value

    return DemodulationResult(
        orders=orders_tuple,
        harmonics=harmonics,
        time=time,
        z=z,
        signal=signal,
    )


def normalize_to_reference(
    sample: dict[int, HarmonicValue] | DemodulationResult,
    reference: dict[int, HarmonicValue] | DemodulationResult,
) -> dict[int, HarmonicValue]:
    """Normalize sample harmonic amplitudes by a reference."""

    sample_harmonics = sample.harmonics if isinstance(sample, DemodulationResult) else sample
    reference_harmonics = (
        reference.harmonics if isinstance(reference, DemodulationResult) else reference
    )

    normalized: dict[int, HarmonicValue] = {}
    for order, value in sample_harmonics.items():
        ref_value = reference_harmonics[order]
        if np.any(np.asarray(ref_value) == 0):
            raise ZeroDivisionError(f"reference harmonic s{order} is zero")
        normalized[order] = value / ref_value
    return normalized
