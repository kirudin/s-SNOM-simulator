from __future__ import annotations

import cmath
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssnom import PointDipoleModel, beta_halfspace, demodulate_tapping


def main() -> None:
    tip = PointDipoleModel(tip_radius=25.0)
    beta = beta_halfspace(epsilon_sample=complex(12.0, 0.5))

    result = demodulate_tapping(
        lambda z: tip.effective_polarizability(z, beta),
        z_min=2.0,
        amplitude=40.0,
        orders=(1, 2, 3, 4),
    )

    for order in result.orders:
        value = result[order]
        phase_deg = math.degrees(cmath.phase(value))
        print(f"s{order}: amplitude={abs(value):.6g}, phase_deg={phase_deg:.6g}")


if __name__ == "__main__":
    main()
