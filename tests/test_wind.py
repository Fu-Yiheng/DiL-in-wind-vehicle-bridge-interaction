import numpy as np

from dilwvb.wind import Crosswind, simulate_turbulence, von_karman_u


def test_variance_over_one_period_equals_the_discretized_spectrum():
    U, Iu, dt = 17.0, 0.2, 0.05
    nfft = 16384
    u = simulate_turbulence([0.0], U, Iu, duration=(nfft - 1) * dt, dt=dt, seed=4)
    f = np.fft.rfftfreq(nfft, dt)
    S = von_karman_u(f, U, Iu, 100.0)
    expected = np.sum(S[1:-1]) * f[1]
    assert np.isclose(np.mean(u[:, 0] ** 2), expected, rtol=1e-8)
    assert 0.9 < expected / (Iu * U) ** 2 < 1.0          # the discretized spectrum holds the variance


def test_neighbouring_points_are_correlated_as_the_coherence_prescribes():
    U, Iu, dx = 10.0, 0.1, 50.0
    f = np.fft.rfftfreq(16384, 0.05)[1:-1]
    S = von_karman_u(f, U, Iu, 100.0)
    expected = np.sum(S * np.exp(-10.0 * f * dx / U)) / np.sum(S)
    r = [np.corrcoef(simulate_turbulence([0.0, dx], U, Iu, 819.0, seed=s).T)[0, 1] for s in range(40)]
    assert abs(np.mean(r) - expected) < 0.05


def test_crosswind_acts_only_on_the_main_span():
    wind = Crosswind(8.0, 0.1, duration=60.0)
    assert wind(-900.0, 10.0) == 0.0 and wind(900.0, 10.0) == 0.0
    assert 4.0 < wind(0.0, 10.0) < 12.0
