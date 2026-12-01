"""Algorithm 1 of the paper run offline: a vehicle crossing the bridge at constant speed.

In the driving simulator the vehicle position and speed come from the simulator and
the steering angle from the human driver, and every iteration runs in real time
(see docs/realtime_loop.md). Here the position advances at a prescribed speed, a
simple lane-keeping law stands in for the driver, and the loop runs as fast as it
can, so that the whole computation can be followed and checked without hardware.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .aero import AeroGeometry, AeroTable, demo_table, wind_loads
from .cueing import CueCompensator, motion_cue
from .deck import Roughness, wheel_input
from .lateral import LateralModel
from .tire import axle_stiffness, cornering_stiffness
from .vehicle import VehicleParameters, VerticalModel, sedan
from .wind import Crosswind


@dataclass
class Scenario:
    deck: object                              # VIVField or DiscreteField
    speed: float = 20.0                       # vehicle speed [m/s]
    U_mean: float = 8.0                       # mean crosswind on the main span [m/s]
    Iu: float = 0.10                          # turbulence intensity of the crosswind [-]
    x_start: float = -900.0                   # position of the vehicle's CG at t = 0 [m]
    x_end: float = 900.0                      # the run ends when the CG passes this position [m]
    dt: float = 0.01                          # time step [s]
    vehicle: VehicleParameters = field(default_factory=sedan)
    aero_table: AeroTable = field(default_factory=demo_table)
    aero_geometry: AeroGeometry = field(default_factory=AeroGeometry)
    roughness_S0: float = 4e-6                # roughness coefficient G_d(n0) [m^3]; 0 for a smooth road
    driver_gains: tuple = (0.2, 0.6, 1.0)     # steering law delta = -k1 e1 - k2 de1/dt - k3 e2
    compensate: tuple = ("lateral", "vertical", "roll")   # compensated platform channels
    grade: Optional[Callable[[float], float]] = None       # grade angle theta_s(x) of the static profile [rad]
    seed: int = 0                             # random roughness and turbulence


@dataclass
class Record:
    """Time histories of a run; per-wheel arrays are ordered FL, RL, FR, RR."""
    t: np.ndarray           # time [s]
    x: np.ndarray           # CG position [m]
    z_in: np.ndarray        # vertical input at the wheels z_r [m], (n, 4)
    zdot_in: np.ndarray     # its rate [m/s], (n, 4)
    q: np.ndarray           # vertical-subsystem displacements, (n, 13)
    qdd: np.ndarray         # vertical-subsystem accelerations, (n, 13)
    Fz: np.ndarray          # tire normal loads [N], (n, 4)
    Ca: np.ndarray          # tire cornering stiffnesses [N/rad], (n, 4)
    Cf: np.ndarray          # front-axle cornering stiffness [N/rad]
    Cr: np.ndarray          # rear-axle cornering stiffness [N/rad]
    delta: np.ndarray       # steering angle [rad]
    Y: np.ndarray           # lateral states [dy/dt, e1, de1/dt, e2, de2/dt], (n, 5)
    Ydot: np.ndarray        # their derivatives, (n, 5)
    U: np.ndarray           # crosswind at the vehicle [m/s]
    Fs: np.ndarray          # wind side force [N]
    cue: np.ndarray         # model cue X_sim, (n, 6)
    cmd: np.ndarray         # compensated platform command, (n, 6)

    def window(self, x0=-825.0, x1=825.0):
        """Mask of the steps with the CG on [x0, x1] (the analysis window of the paper)."""
        return (self.x >= x0) & (self.x <= x1)


def run_crossing(sc: Scenario) -> Record:
    p = sc.vehicle
    duration = (sc.x_end - sc.x_start) / sc.speed
    n_steps = int(np.ceil(duration / sc.dt)) + 1
    margin = p.lf + p.lr + 10.0
    roughness = (Roughness(sc.roughness_S0, sc.x_start - margin, sc.x_end + margin, seed=sc.seed)
                 if sc.roughness_S0 > 0 else None)
    wind = Crosswind(sc.U_mean, sc.Iu, duration + 1.0, seed=sc.seed + 1)
    vertical = VerticalModel(p, sc.dt)
    lateral = LateralModel(p, sc.dt)
    compensator = CueCompensator(sc.compensate, T0=sc.dt)
    k1, k2, k3 = sc.driver_gains
    offsets = np.array([p.lf, -p.lr, p.lf, -p.lr])

    out = {name: [] for name in Record.__dataclass_fields__}
    z0, _ = wheel_input(sc.deck, roughness, sc.x_start + offsets, 0.0, sc.speed)
    vertical.place_on_road(z0)

    for n in range(n_steps):
        t = n * sc.dt
        x = sc.x_start + sc.speed * t                                  # 3: vehicle position
        z, zdot = wheel_input(sc.deck, roughness, x + offsets, t, sc.speed)   # 4: Eqs. (13)-(15), (20)-(22)
        U = wind(x, t)
        Fs, Ms, Q_wind = wind_loads(U, sc.speed, sc.aero_table, sc.aero_geometry)   # Eq. (8)
        vertical.step(vertical.road_force(z, zdot) + Q_wind)          # 5: Eq. (3)
        Fz = vertical.tire_loads(z, zdot)                              # Eq. (4)
        Ca = cornering_stiffness(Fz)                                   # 6: Eq. (5)
        Cf, Cr = axle_stiffness(Ca)                                    # 7: Eq. (6)
        e1, e1dot, e2 = lateral.Y[1], lateral.Y[2], lateral.Y[3]
        delta = -k1 * e1 - k2 * e1dot - k3 * e2                        # 9: steering input
        Y, Ydot = lateral.step(Cf, Cr, sc.speed, delta, Fs, Ms)        # 8, 10: Eq. (10)
        grade = sc.grade(x) if sc.grade else 0.0
        cue = motion_cue(vertical.q, vertical.qdd, Y, Ydot, grade)     # Eqs. (23)-(24)
        cmd = compensator(cue, t)                                      # Eq. (28)

        for name, value in (("t", t), ("x", x), ("z_in", z), ("zdot_in", zdot), ("q", vertical.q),
                            ("qdd", vertical.qdd), ("Fz", Fz), ("Ca", Ca), ("Cf", Cf), ("Cr", Cr),
                            ("delta", delta), ("Y", Y), ("Ydot", Ydot), ("U", U), ("Fs", Fs),
                            ("cue", cue), ("cmd", cmd)):
            out[name].append(np.array(value, copy=True))
    return Record(**{name: np.array(values) for name, values in out.items()})
