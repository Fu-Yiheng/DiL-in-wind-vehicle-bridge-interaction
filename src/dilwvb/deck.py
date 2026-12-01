"""Bridge-motion input at the tire contact points (Section 2.3).

The vertical input at wheel i is z_r,i = y(x_i(t), t) + r(x_i) (Eqs. 13 and 20) and its
rate is dz_r,i/dt = dy/dt + v (dy/dx + dr/dx), evaluated at the wheel (Eqs. 14, 15, 22).
The deck displacement y comes either from the analytical VIV field (VIVField) or from
a discrete space-time field (DiscreteField). Positions are world coordinates; the main
span runs from x0 to x1 and the deck displacement is zero outside it.
"""
from __future__ import annotations

import numpy as np


class VIVField:
    """Eq. (12): y_VIV(x, t) = A sin(n pi s / L) sin(2 pi f t + phi), s = x - x0, L = x1 - x0."""

    def __init__(self, A, f, n, x0=-825.0, x1=825.0, phase=0.0):
        self.A, self.f, self.n, self.phase = float(A), float(f), int(n), float(phase)
        self.x0, self.x1 = float(x0), float(x1)

    def evaluate(self, x, t):
        """Displacement and its x and t derivatives at the positions x [m] and time t [s]."""
        x = np.asarray(x, dtype=float)
        on = (x >= self.x0) & (x <= self.x1)
        k = self.n * np.pi / (self.x1 - self.x0)
        w = 2.0 * np.pi * self.f
        shape, slope = np.sin(k * (x - self.x0)), k * np.cos(k * (x - self.x0))
        y = self.A * shape * np.sin(w * t + self.phase)
        dydx = self.A * slope * np.sin(w * t + self.phase)
        dydt = self.A * w * shape * np.cos(w * t + self.phase)
        return y * on, dydx * on, dydt * on


class DiscreteField:
    """Discrete displacement field y_buf(x_i, t_j) of Section 2.3.2.

    The derivatives are central finite differences at the grid points (Eq. 21; one-sided
    at the edges of the grid), and the displacement and both derivatives are linearly
    interpolated in space and time at the wheel (Eq. 22). After the end of the record
    the last time step is held.
    """

    def __init__(self, s, t, Y, x0=-825.0):
        self.s = np.asarray(s, dtype=float)    # positions measured from the deck start [m]
        self.t = np.asarray(t, dtype=float)    # time instants [s]
        self.Y = np.asarray(Y, dtype=float)    # displacement [m], shape (len(t), len(s))
        if self.Y.shape != (self.t.size, self.s.size):
            raise ValueError("Y must have shape (len(t), len(s))")
        self.x0 = float(x0)
        self.dYdx = np.gradient(self.Y, self.s, axis=1)   # Eq. (21a)
        self.dYdt = np.gradient(self.Y, self.t, axis=0)   # Eq. (21b)

    @classmethod
    def load(cls, path, x0=-825.0):
        """Read a field stored as .npz with arrays s [m], t [s] and y [m] (see data/README.md)."""
        with np.load(path) as d:
            return cls(d["s"], d["t"], d["y"], x0)

    def evaluate(self, x, t):
        """Displacement and its x and t derivatives at the positions x [m] and time t [s]."""
        s = np.asarray(x, dtype=float) - self.x0
        on = (s >= self.s[0]) & (s <= self.s[-1])
        tq = min(max(float(t), self.t[0]), self.t[-1])
        i = min(max(int(np.searchsorted(self.t, tq, side="right")) - 1, 0), self.t.size - 2)
        wt = (tq - self.t[i]) / (self.t[i + 1] - self.t[i])
        sq = np.clip(s, self.s[0], self.s[-1])
        j = np.clip(np.searchsorted(self.s, sq, side="right") - 1, 0, self.s.size - 2)
        ws = (sq - self.s[j]) / (self.s[j + 1] - self.s[j])

        def bilinear(F):
            row0 = (1.0 - ws) * F[i, j] + ws * F[i, j + 1]
            row1 = (1.0 - ws) * F[i + 1, j] + ws * F[i + 1, j + 1]
            return ((1.0 - wt) * row0 + wt * row1) * on

        return bilinear(self.Y), bilinear(self.dYdx), bilinear(self.dYdt)


class Roughness:
    """Road roughness r(x) as a sum of cosines with random phases.

    r(x) = sum_k sqrt(2 G_d(n_k) dn) cos(2 pi n_k x + phi_k),  G_d(n) = S0 (n / n0)^-2,
    n0 = 0.1 cycle/m, n_k spread uniformly over [n_lo, n_hi]. The profile is computed once
    on a grid and interpolated linearly; dr/dx is the slope of the grid segment.
    """

    def __init__(self, S0=4e-6, x0=-2000.0, x1=2000.0, dx=0.1, n_lo=0.01, n_hi=10.0, N=2048, seed=0):
        self.x = np.arange(x0, x1 + 0.5 * dx, dx)
        dn = (n_hi - n_lo) / N
        n = n_lo + (np.arange(1, N + 1) - 0.5) * dn
        amp = np.sqrt(2.0 * S0 * (n / 0.1) ** -2 * dn)
        phase = np.random.default_rng(seed).uniform(0.0, 2.0 * np.pi, N)
        self.r = np.zeros_like(self.x)
        for k in range(0, N, 64):                       # in blocks to limit memory
            sl = slice(k, k + 64)
            self.r += np.cos(2.0 * np.pi * np.outer(self.x, n[sl]) + phase[sl]) @ amp[sl]
        self.slope = np.diff(self.r) / np.diff(self.x)

    def evaluate(self, x):
        """r(x) and dr/dx at the positions x [m]."""
        x = np.asarray(x, dtype=float)
        j = np.clip(np.searchsorted(self.x, x, side="right") - 1, 0, self.x.size - 2)
        return np.interp(x, self.x, self.r), self.slope[j]


def wheel_input(deck, roughness, x_wheels, t, v):
    """Vertical input z_r and its rate at the wheels (Eqs. 13-15 for VIV, Eqs. 20-22 for a discrete field).

    deck      : VIVField or DiscreteField
    roughness : Roughness or None
    x_wheels  : world positions of the four contact points [m]
    t, v      : time [s] and vehicle speed [m/s]
    """
    y, dydx, dydt = deck.evaluate(x_wheels, t)
    if roughness is None:
        r, drdx = 0.0, 0.0
    else:
        r, drdx = roughness.evaluate(x_wheels)
    return y + r, dydt + v * (dydx + drdx)
