"""Wind loads on the vehicle (Eq. 8) and the generalized loads they apply to the 13-DOF model."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AeroGeometry:
    rho: float = 1.225      # air density [kg/m^3]
    A_side: float = 8.0     # reference area A_ref of the side force and yaw moment (Eq. 8) [m^2]
    A_front: float = 3.2    # reference area of the lift and of the pitch and roll moments [m^2]
    L_ref: float = 2.5      # reference length of the pitch and roll moments [m]
    h_cg: float = 1.2       # arm of the yaw moment when the table has no yaw-moment coefficient [m]


@dataclass(frozen=True)
class AeroTable:
    """Static aerodynamic coefficients versus the yaw angle beta of the relative wind (0-180 deg)."""
    beta_deg: np.ndarray
    side: np.ndarray        # lateral-force coefficient, C_d(beta) in Eq. (8c)
    lift: np.ndarray
    pitch: np.ndarray
    roll: np.ndarray

    def coefficients(self, beta_deg):
        """Coefficients at beta; a wind from the other side (beta < 0) mirrors the side force and the roll moment."""
        b = float(beta_deg)
        sign = -1.0 if b < 0.0 else 1.0
        b = abs(b) % 360.0
        if b > 180.0:
            b = 360.0 - b
        get = lambda c: float(np.interp(b, self.beta_deg, c))  # noqa: E731
        return sign * get(self.side), get(self.lift), get(self.pitch), sign * get(self.roll)


def demo_table() -> AeroTable:
    """Coefficients used in the demonstrations of the paper (heavy vehicle, digitized from the
    doctoral thesis of W. Han on wind-vehicle-bridge coupled vibration).
    Replace them with the coefficients of the vehicle studied."""
    return AeroTable(
        beta_deg=np.arange(0.0, 181.0, 10.0),
        side=np.array([-0.00714, -0.35837, -0.68754, -0.99361, -1.31404, -1.50706, -1.64754, -1.71519,
                       -1.79420, -1.77963, -1.75944, -1.64385, -1.58973, -1.42241, -1.19420, -0.91297,
                       -0.56481, -0.19818, 0.00000]),
        lift=np.array([-0.00438, 0.18353, 0.38725, 0.40353, 0.34178, 0.34050, 0.26822, 0.04375,
                       -0.13475, -0.30475, -0.39266, -0.59497, -0.76150, -0.75894, -0.68663, -0.57737,
                       -0.39819, -0.18388, 0.00000]),
        pitch=np.array([-0.04134, -0.18606, -0.03653, -0.00319, -0.16516, -0.14841, -0.10600, -0.11425,
                        -0.07309, -0.11122, -0.15309, -0.10353, 0.18891, 0.42500, 0.65722, 0.61813,
                        0.58231, 0.33184, 0.25503]),
        roll=np.array([0.15941, 0.47045, 0.77060, 1.03863, 1.25657, 1.37647, 1.52888, 1.57793,
                       1.66953, 1.67799, 1.65088, 1.54167, 1.50947, 1.38147, 1.22150, 1.01146,
                       0.68954, 0.30282, 0.00000]),
    )


def relative_wind(U, vx):
    """Eqs. (8a) and (8b): speed U_r and angle beta [rad] of the wind relative to the moving vehicle."""
    return float(np.hypot(vx, U)), float(np.arctan2(U, vx))


def wind_loads(U, vx, table: AeroTable, geom: AeroGeometry = AeroGeometry()):
    """Side force F_s and yaw moment M_s of Eq. (8), and the generalized wind load on the 13 DOFs.

    The table of the demonstrations has no yaw-moment coefficient, so the yaw moment
    is taken as F_s h_cg, i.e. C_M = C_d h_cg / L_ref in Eq. (8d).
    Returns (F_s, M_s, Q) with Q of length 13 (heave, lateral, pitch, roll, yaw entries).
    """
    Q = np.zeros(13)
    Ur, beta = relative_wind(U, vx)
    if Ur < 1e-3:
        return 0.0, 0.0, Q
    c_side, c_lift, c_pitch, c_roll = table.coefficients(np.degrees(beta))
    q = 0.5 * geom.rho * Ur ** 2
    Fs = q * geom.A_side * c_side                     # Eq. (8c)
    Ms = Fs * geom.h_cg                               # Eq. (8d) with C_M = C_d h_cg / L_ref
    Q[0] = q * geom.A_front * c_lift                  # lift on the body heave
    Q[1] = Fs                                         # side force on the body lateral DOF
    Q[2] = q * geom.A_front * geom.L_ref * c_pitch    # pitching moment
    Q[3] = q * geom.A_front * geom.L_ref * c_roll     # rolling moment
    Q[4] = Ms                                         # yawing moment
    return Fs, Ms, Q
