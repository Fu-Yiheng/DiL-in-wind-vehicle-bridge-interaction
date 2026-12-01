from pathlib import Path

import numpy as np

from dilwvb.deck import DiscreteField, Roughness, VIVField, wheel_input

FIELD = Path(__file__).resolve().parents[1] / "data" / "buffeting_field_B3.npz"


def test_viv_field_vanishes_at_the_towers_and_off_the_span():
    viv = VIVField(0.1, 0.37, 4)
    y, dydx, dydt = viv.evaluate([-900.0, -825.0, 825.0, 900.0], 1.3)
    assert np.allclose(y, 0.0, atol=1e-12) and np.allclose(dydt, 0.0, atol=1e-12)
    assert dydx[0] == 0.0 and dydx[3] == 0.0


def test_viv_derivatives_match_finite_differences():
    viv = VIVField(0.1, 0.37, 4)
    x, t, h = np.array([-500.0, 0.0, 333.0]), 2.7, 1e-6
    y, dydx, dydt = viv.evaluate(x, t)
    assert np.allclose(dydx, (viv.evaluate(x + h, t)[0] - viv.evaluate(x - h, t)[0]) / (2 * h), atol=1e-8)
    assert np.allclose(dydt, (viv.evaluate(x, t + h)[0] - viv.evaluate(x, t - h)[0]) / (2 * h), atol=1e-8)


def test_discrete_field_reproduces_a_smooth_field():
    viv = VIVField(0.1, 0.37, 4)
    s, t = np.arange(0.0, 1650.1, 5.0), np.arange(0.0, 60.0, 0.05)
    Y = np.array([viv.evaluate(s - 825.0, tj)[0] for tj in t])
    field = DiscreteField(s, t, Y)
    rng = np.random.default_rng(0)
    for _ in range(50):
        x, tq = rng.uniform(-820, 820, 4), rng.uniform(1.0, 59.0)
        exact, approx = viv.evaluate(x, tq), field.evaluate(x, tq)
        assert np.allclose(approx[0], exact[0], atol=5e-3 * 0.1)              # displacement
        assert np.allclose(approx[1], exact[1], atol=1e-2 * 0.1 * 4 * np.pi / 1650)   # d/dx
        assert np.allclose(approx[2], exact[2], atol=1e-2 * 0.1 * 2 * np.pi * 0.37)   # d/dt


def test_published_b3_field():
    field = DiscreteField.load(FIELD)
    assert field.Y.shape == (12001, 331)
    assert np.isclose(field.s[0], 0.0) and np.isclose(field.s[-1], 1650.0)
    assert np.isclose(field.t[-1], 600.0)
    assert np.all(field.Y[:, 0] == 0.0) and np.all(field.Y[:, -1] == 0.0)   # towers
    assert 0.1 < np.abs(field.Y).max() < 0.3


def test_roughness_variance_matches_its_spectrum():
    rough = Roughness(S0=4e-6, x0=-2000.0, x1=2000.0, seed=3)
    dn = (10.0 - 0.01) / 2048
    n = 0.01 + (np.arange(1, 2049) - 0.5) * dn
    expected = np.sum(4e-6 * (n / 0.1) ** -2 * dn)
    assert 0.5 * expected < np.var(rough.r) < 1.5 * expected


def test_wheel_input_adds_roughness_and_the_convective_term():
    viv, rough = VIVField(0.1, 0.37, 4), Roughness(seed=1)
    x, t, v = np.array([10.0, 7.32, 10.0, 7.32]), 4.0, 20.0
    z, zdot = wheel_input(viv, rough, x, t, v)
    y, dydx, dydt = viv.evaluate(x, t)
    r, drdx = rough.evaluate(x)
    assert np.allclose(z, y + r) and np.allclose(zdot, dydt + v * (dydx + drdx))
