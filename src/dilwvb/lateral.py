"""Lateral subsystem: bicycle model in error coordinates (Eqs. 7, 9-11 and A.4-A.5).

State vector (Eq. 11): Y = [dy/dt, e1, de1/dt, e2, de2/dt], with e1 the lateral offset
from the lane reference and e2 the heading error.

The axle cornering stiffnesses C_f and C_r are positive, as in Eqs. (6) and (7).
`state_matrices` writes A and B with the signed stiffnesses c_f = -C_f and c_r = -C_r
(the tire force opposes the slip angle); with c = -C its entries are those of
Eqs. (A.4) and (A.5).
"""
from __future__ import annotations

import numpy as np

from .vehicle import VehicleParameters


def state_matrices(Cf, Cr, vx, m, Iz, lf, lr, Fs=0.0, Ms=0.0):
    """A, B and C of Eq. (10), as written out in Eqs. (A.4) and (A.5)."""
    cf, cr = -abs(Cf), -abs(Cr)            # signed stiffnesses c = -C (see the module docstring)
    v = max(vx, 0.5)                       # avoids the 1/v_x singularity at standstill
    A = np.zeros((5, 5))
    A[0, 0] = (cf + cr) / (m * v)
    A[0, 4] = (lf * cf - lr * cr) / (m * v) - v
    A[1, 2] = 1.0
    A[2, 2] = (cf + cr) / (m * v)
    A[2, 3] = -(cf + cr) / m
    A[2, 4] = (lf * cf - lr * cr) / (m * v)
    A[3, 4] = 1.0
    A[4, 2] = (cf * lf - cr * lr) / (Iz * v)
    A[4, 3] = -(cf * lf - cr * lr) / Iz
    A[4, 4] = (cf * lf ** 2 + cr * lr ** 2) / (Iz * v)
    B = np.array([-cf / m, 0.0, -cf / m, 0.0, -cf * lf / Iz])
    C = np.array([-Fs / m, 0.0, -Fs / m, 0.0, Ms / Iz])
    return A, B, C


class LateralModel:
    """Eq. (10) advanced with one fourth-order Runge-Kutta step per loop iteration."""

    def __init__(self, p: VehicleParameters, dt: float = 0.01):
        self.p = p
        self.dt = dt
        self.Y = np.zeros(5)

    def step(self, Cf, Cr, vx, delta, Fs=0.0, Ms=0.0):
        """Advance Y by one step with the current axle stiffnesses, steering angle and wind loads.

        Returns (Y, dY/dt) at the end of the step; dY/dt[2] is the lateral acceleration
        d^2 e1/dt^2 used for the motion cue (Eq. 24e).
        """
        A, B, C = state_matrices(Cf, Cr, vx, self.p.m, self.p.Jz, self.p.lf, self.p.lr, Fs, Ms)

        def f(Y):
            return A @ Y + B * delta + C

        h = self.dt
        k1 = h * f(self.Y)
        k2 = h * f(self.Y + 0.5 * k1)
        k3 = h * f(self.Y + 0.5 * k2)
        k4 = h * f(self.Y + k3)
        self.Y = self.Y + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        return self.Y, f(self.Y)
