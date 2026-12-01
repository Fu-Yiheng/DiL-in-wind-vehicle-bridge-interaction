"""Vertical subsystem of the vehicle model (Section 2.2 and Appendices A.1-A.2).

The 13 generalized coordinates of Eq. (2), with their 0-based index:

    0  z_v      body heave              5  z_u1   6  y_u1    wheel 1, front left
    1  y_v      body lateral            7  z_u2   8  y_u2    wheel 2, rear left
    2  theta_v  body pitch              9  z_u3  10  y_u3    wheel 3, front right
    3  phi_v    body roll              11  z_u4  12  y_u4    wheel 4, rear right
    4  psi_v    body yaw

The coordinates are measured from the static equilibrium; the static wheel loads
are added back in the tire normal forces (Eq. 4).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G = 9.81                                    # gravitational acceleration [m/s^2]
Z_WHEEL = np.array([5, 7, 9, 11])           # vertical DOFs of the wheels FL, RL, FR, RR
Y_WHEEL = np.array([6, 8, 10, 12])          # lateral DOFs of the wheels


@dataclass(frozen=True)
class VehicleParameters:
    """Parameters of the 13-DOF model. Per-wheel tuples are ordered FL, RL, FR, RR."""
    m: float            # body mass [kg]
    Jy: float           # pitch moment of inertia [kg m^2]
    Jx: float           # roll moment of inertia [kg m^2]
    Jz: float           # yaw moment of inertia [kg m^2]
    mu: tuple           # unsprung masses [kg]
    lf: float           # distance from the CG to the front axle [m]
    lr: float           # distance from the CG to the rear axle [m]
    b1: float           # half track width [m]
    h1: float           # vertical arm of the lateral suspension forces [m]
    kuz: tuple          # vertical suspension stiffness [N/m]
    cuz: tuple          # vertical suspension damping [N s/m]
    kuy: tuple          # lateral suspension stiffness [N/m]
    cuy: tuple          # lateral suspension damping [N s/m]
    klz: tuple          # vertical tire stiffness [N/m]
    clz: tuple          # vertical tire damping [N s/m]
    kly: tuple          # lateral tire stiffness [N/m]
    cly: tuple          # lateral tire damping [N s/m]

    def static_wheel_loads(self) -> np.ndarray:
        """F_g,i of Eq. (4): share of the body weight carried by each wheel plus the wheel's own weight."""
        L = self.lf + self.lr
        body_share = np.array([self.lr, self.lf, self.lr, self.lf]) / (2.0 * L)
        return body_share * self.m * G + np.asarray(self.mu, dtype=float) * G


def sedan() -> VehicleParameters:
    """Sedan parameter set used in the demonstrations of the paper."""
    four = lambda value: (value,) * 4  # noqa: E731
    return VehicleParameters(
        m=1600.0, Jy=1850.0, Jx=506.0, Jz=1.0e5, mu=four(39.5),
        lf=1.34, lr=1.34, b1=0.80, h1=0.40,
        kuz=four(176e3), cuz=four(0.8e3), kuy=four(79.5e3), cuy=four(0.8e3),
        klz=four(176e3), clz=four(0.8e3), kly=four(79.5e3), cly=four(0.8e3),
    )


def deformation_gradients(p: VehicleParameters):
    """Gradients g_z,i and g_y,i of the suspension deformations of Eq. (A.2), shape (4, 13) each.

    eps_z,i = z_v - xi_i theta_v + eta_i b1 phi_v - z_ui
    eps_y,i = y_v + h1 phi_v + xi_i psi_v - y_ui
    with xi_i = lf for the front wheels, -lr for the rear wheels, and eta_i = -1 for
    the left wheels, +1 for the right wheels.
    """
    xi = (p.lf, -p.lr, p.lf, -p.lr)
    eta = (-1.0, -1.0, 1.0, 1.0)
    gz = np.zeros((4, 13))
    gy = np.zeros((4, 13))
    for i in range(4):
        gz[i, [0, 2, 3, Z_WHEEL[i]]] = [1.0, -xi[i], eta[i] * p.b1, -1.0]
        gy[i, [1, 3, 4, Y_WHEEL[i]]] = [1.0, p.h1, xi[i], -1.0]
    return gz, gy


def system_matrices(p: VehicleParameters):
    """Mass, damping and stiffness matrices of Eq. (3), assembled as in Eqs. (A.1)-(A.3)."""
    M = np.diag([p.m, p.m, p.Jy, p.Jx, p.Jz] + [m for m in p.mu for _ in range(2)])
    gz, gy = deformation_gradients(p)

    def assemble(susp_z, susp_y, tire_z, tire_y):
        A = np.zeros((13, 13))
        for i in range(4):
            A += susp_z[i] * np.outer(gz[i], gz[i]) + susp_y[i] * np.outer(gy[i], gy[i])
            A[Z_WHEEL[i], Z_WHEEL[i]] += tire_z[i]
            A[Y_WHEEL[i], Y_WHEEL[i]] += tire_y[i]
        return A

    C = assemble(p.cuz, p.cuy, p.clz, p.cly)
    K = assemble(p.kuz, p.kuy, p.klz, p.kly)
    return M, C, K


class VerticalModel:
    """Eq. (3) integrated with the Newmark method (gamma = 1/2, beta = 1/6) at a fixed step."""

    GAMMA = 0.5
    BETA = 1.0 / 6.0

    def __init__(self, p: VehicleParameters, dt: float = 0.01):
        self.p = p
        self.dt = dt
        self.M, self.C, self.K = system_matrices(p)
        self.Fg = p.static_wheel_loads()
        self.klz = np.asarray(p.klz, dtype=float)
        self.clz = np.asarray(p.clz, dtype=float)
        g, b = self.GAMMA, self.BETA
        self._a = (1.0 / (b * dt * dt), g / (b * dt), 1.0 / (b * dt), 1.0 / (2.0 * b) - 1.0,
                   g / b - 1.0, 0.5 * dt * (g / b - 2.0), (1.0 - g) * dt, g * dt)
        a0, a1 = self._a[:2]
        self._Kd_inv = np.linalg.inv(self.K + a0 * self.M + a1 * self.C)
        self.q = np.zeros(13)      # displacements
        self.qd = np.zeros(13)     # velocities
        self.qdd = np.zeros(13)    # accelerations

    def place_on_road(self, zr):
        """Initial state: wheels resting on the road surface, body heave and pitch following the wheels."""
        zr = np.asarray(zr, dtype=float)
        self.q[:] = 0.0
        self.qd[:] = 0.0
        self.qdd[:] = 0.0
        self.q[Z_WHEEL] = zr
        z_front = 0.5 * (zr[0] + zr[2])
        z_rear = 0.5 * (zr[1] + zr[3])
        L = self.p.lf + self.p.lr
        self.q[0] = (z_front * self.p.lr + z_rear * self.p.lf) / L
        self.q[2] = -(z_front - z_rear) / L

    def road_force(self, zr, zr_dot) -> np.ndarray:
        """Generalized force of the wheel inputs in Eq. (3): k_lz z_r + c_lz dz_r/dt on each vertical wheel DOF."""
        F = np.zeros(13)
        F[Z_WHEEL] = self.klz * np.asarray(zr) + self.clz * np.asarray(zr_dot)
        return F

    def step(self, F):
        """Advance the state by one step under the generalized force F (road input plus wind loads)."""
        a0, a1, a2, a3, a4, a5, a6, a7 = self._a
        P = (F + self.M @ (a0 * self.q + a2 * self.qd + a3 * self.qdd)
             + self.C @ (a1 * self.q + a4 * self.qd + a5 * self.qdd))
        q_new = self._Kd_inv @ P
        qdd_new = a0 * (q_new - self.q) - a2 * self.qd - a3 * self.qdd
        self.qd = self.qd + a6 * self.qdd + a7 * qdd_new
        self.q = q_new
        self.qdd = qdd_new

    def tire_loads(self, zr, zr_dot) -> np.ndarray:
        """Eq. (4): F_z,i = F_g,i + k_lz,i (z_r,i - z_u,i) + c_lz,i (dz_r,i/dt - dz_u,i/dt)."""
        return (self.Fg + self.klz * (np.asarray(zr) - self.q[Z_WHEEL])
                + self.clz * (np.asarray(zr_dot) - self.qd[Z_WHEEL]))
