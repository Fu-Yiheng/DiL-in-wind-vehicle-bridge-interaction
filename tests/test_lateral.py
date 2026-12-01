import numpy as np

from dilwvb.lateral import LateralModel, state_matrices
from dilwvb.vehicle import sedan


def test_error_coordinates_stay_consistent():
    # Eq. (9a): de1/dt = dy/dt + v_x e2 holds along the solution
    p = sedan()
    lm = LateralModel(p)
    for k in range(3000):
        Y, _ = lm.step(150e3, 140e3, 20.0, 0.01 * np.sin(0.5 * k * 0.01), Fs=-2000.0, Ms=-2400.0)
        assert np.isclose(Y[2], Y[0] + 20.0 * Y[3], atol=1e-9)


def test_steady_turning_reaches_the_bicycle_model_solution():
    p = sedan()
    Cf, Cr, v, delta = 150e3, 140e3, 20.0, 0.01
    lm = LateralModel(p)
    for _ in range(6000):
        Y, _ = lm.step(Cf, Cr, v, delta)
    A, B, _ = state_matrices(Cf, Cr, v, p.m, p.Jz, p.lf, p.lr)
    # (dy/dt, yaw rate) subsystem of Eq. (7): d/dt [vy, r] = A2 [vy, r] + b delta
    A2 = np.array([[A[0, 0], A[0, 4]], [A[4, 2], A[4, 4]]])
    steady = -np.linalg.solve(A2, np.array([B[0], B[4]]) * delta)
    assert np.allclose([Y[0], Y[4]], steady, rtol=1e-4)
