"""Load-dependent cornering stiffness (Eqs. 5 and 6) and its largest reduction in a crossing (Table 2)."""
from __future__ import annotations

import numpy as np

# Tire of the demonstrations (Fig. 3): normal load [N] -> cornering stiffness, tabulated in
# N per 0.1 degree and converted to N/rad. Beyond the table ends the end values are kept.
TABLE_FZ = np.array([0.0, 3000.0, 4500.0, 6000.0, 10500.0, 20000.0, 25000.0])
TABLE_CA = np.array([0.0, 121.8, 137.5, 136.1, 127.31, 107.43, 107.43]) * 1800.0 / np.pi


def cornering_stiffness(Fz, table_fz=TABLE_FZ, table_ca=TABLE_CA):
    """Eq. (5): C_alpha(F_z) by linear interpolation of the table [N/rad]."""
    return np.interp(Fz, table_fz, table_ca)


def axle_stiffness(Ca):
    """Eq. (6): C_f = C_alpha,1 + C_alpha,3 and C_r = C_alpha,2 + C_alpha,4 (wheels FL, RL, FR, RR)."""
    Ca = np.asarray(Ca)
    return Ca[..., 0] + Ca[..., 2], Ca[..., 1] + Ca[..., 3]


def max_stiffness_reduction(Cf) -> float:
    """Largest reduction of C_f relative to its mean over the window, Delta C_f^max of Table 2 [%]."""
    Cf = np.asarray(Cf, dtype=float)
    mean = Cf.mean()
    return float((mean - Cf.min()) / mean * 100.0)
