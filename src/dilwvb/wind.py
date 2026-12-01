"""Crosswind acting on the vehicle along the main span: U(x, t) = U_mean + u(x, t).

The fluctuation u is stationary Gaussian turbulence simulated at points along the span
by the spectral representation method, with the von Karman spectrum and the Davenport
root-coherence exp(-C f dx / U_mean). Off the main span the crosswind is zero.
"""
from __future__ import annotations

import numpy as np


def von_karman_u(f, U, Iu, Lu):
    """One-sided von Karman spectrum of the along-wind turbulence [m^2/s^2/Hz]."""
    f = np.asarray(f, dtype=float)
    return (Iu * U) ** 2 * 4.0 * (Lu / U) / (1.0 + 70.8 * (f * Lu / U) ** 2) ** (5.0 / 6.0)


def simulate_turbulence(x, U, Iu, duration, dt=0.05, Lu=100.0, C=10.0, seed=0):
    """Turbulence u at the increasing positions x, returned with shape (n_t, len(x)).

    Because the exponential coherence makes the field Markovian along x, the Cholesky
    factor of the cross-spectral matrix is built point by point: the Fourier
    coefficient at point j is that of point j-1 times exp(-a dx) plus an independent
    part of weight sqrt(1 - exp(-2 a dx)), with a = C f / U.
    """
    x = np.asarray(x, dtype=float)
    nt = int(np.ceil(duration / dt - 1e-9)) + 1
    nfft = 2 ** int(np.ceil(np.log2(nt)))
    f = np.fft.rfftfreq(nfft, dt)
    S = von_karman_u(f, U, Iu, Lu)
    S[0] = S[-1] = 0.0                                   # no mean and no Nyquist component
    scale = 0.5 * nfft * np.sqrt(2.0 * S * f[1])         # irfft scaling of sqrt(2 S df) cos(...)
    rng = np.random.default_rng(seed)
    phases = lambda: np.exp(2j * np.pi * rng.random(f.size))  # noqa: E731
    u = np.empty((nt, x.size))
    Z = phases()
    u[:, 0] = np.fft.irfft(scale * Z, nfft)[:nt]
    for j in range(1, x.size):
        decay = np.exp(-C * f * (x[j] - x[j - 1]) / U)
        Z = Z * decay + np.sqrt(1.0 - decay ** 2) * phases()
        u[:, j] = np.fft.irfft(scale * Z, nfft)[:nt]
    return u


class Crosswind:
    """Crosswind speed U(x, t) at the vehicle position, interpolated linearly between the wind points."""

    def __init__(self, U_mean, Iu, duration, x0=-825.0, x1=825.0, spacing=50.0, dt=0.05,
                 Lu=100.0, C=10.0, seed=0):
        self.U_mean = float(U_mean)
        self.x0, self.x1 = float(x0), float(x1)
        self.xp = np.linspace(x0, x1, int(round((x1 - x0) / spacing)) + 1)
        self.dt = dt
        if self.U_mean > 0.0 and Iu > 0.0:
            # at least 600 s, so that the frequency step resolves the low-frequency part of the spectrum
            self.u = simulate_turbulence(self.xp, self.U_mean, Iu, max(duration, 600.0), dt, Lu, C, seed)
        else:
            self.u = np.zeros((int(np.ceil(duration / dt - 1e-9)) + 1, self.xp.size))

    def __call__(self, x, t):
        if not self.x0 <= x <= self.x1:
            return 0.0
        k = min(int(t / self.dt), self.u.shape[0] - 2)
        w = min(max(t / self.dt - k, 0.0), 1.0)
        row = (1.0 - w) * self.u[k] + w * self.u[k + 1]
        return self.U_mean + float(np.interp(x, self.xp, row))
