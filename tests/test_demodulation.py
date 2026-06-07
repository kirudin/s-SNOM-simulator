from __future__ import annotations

import numpy as np
import pytest

from ssnom.demodulation import demodulate_tapping, demodulate_tapping_batched, normalize_to_reference


def test_demodulate_known_cosine_signal() -> None:
    result = demodulate_tapping(
        lambda z: 3 + 2 * np.cos(result_time_from_z(z)),
        z_min=0,
        amplitude=0,
        orders=(0, 1, 2),
        num_time_samples=256,
    )

    assert result[0] == pytest.approx(3)
    assert result[1] == pytest.approx(1)
    assert abs(result[2]) < 1e-12


def test_normalize_to_reference() -> None:
    normalized = normalize_to_reference({1: 2 + 2j, 2: 4}, {1: 2, 2: 2})

    assert normalized[1] == 1 + 1j
    assert normalized[2] == 2


def test_normalize_to_reference_accepts_arrays() -> None:
    normalized = normalize_to_reference(
        {2: np.array([2 + 2j, 4 + 0j])},
        {2: np.array([2 + 0j, 2 + 0j])},
    )

    assert normalized[2] == pytest.approx(np.array([1 + 1j, 2 + 0j]))


def test_demodulate_batched_preserves_leading_axes() -> None:
    result = demodulate_tapping_batched(
        lambda z: np.stack(
            (
                3 + 2 * np.cos(result_time_from_z(z)),
                5 + 4 * np.cos(result_time_from_z(z)),
            )
        ),
        z_min=0,
        amplitude=0,
        orders=(0, 1),
        num_time_samples=256,
    )

    assert result[0] == pytest.approx(np.array([3, 5]))
    assert result[1] == pytest.approx(np.array([1, 2]))


def result_time_from_z(z: np.ndarray) -> np.ndarray:
    return np.linspace(0, 2 * np.pi, z.size, endpoint=False)
