import numpy as np
from scipy.linalg import eigh

from dilwvb.vehicle import G, VerticalModel, sedan, system_matrices


def test_matrices_are_symmetric_and_positive_definite():
    M, C, K = system_matrices(sedan())
    for A in (M, C, K):
        assert np.allclose(A, A.T)
    assert np.all(np.linalg.eigvalsh(M) > 0)
    assert np.all(np.linalg.eigvalsh(K) > 0)


def test_static_wheel_loads_carry_the_vehicle_weight():
    p = sedan()
    assert np.isclose(p.static_wheel_loads().sum(), (p.m + sum(p.mu)) * G)


def test_body_bounce_frequency_is_that_of_a_passenger_car():
    M, _, K = system_matrices(sedan())
    w2, modes = eigh(K, M)
    heave_share = modes[0] ** 2 * M[0, 0]          # share of each mode's kinetic energy in body heave
    f_bounce = np.sqrt(w2[np.argmax(heave_share)]) / (2 * np.pi)
    assert 2.2 < f_bounce < 2.5


def test_uniform_road_lift_moves_the_vehicle_as_a_rigid_body():
    vm = VerticalModel(sedan(), dt=0.01)
    z, zdot = np.full(4, 0.01), np.zeros(4)
    for _ in range(3000):
        vm.step(vm.road_force(z, zdot))
    assert np.isclose(vm.q[0], 0.01, atol=1e-5)                      # body heave follows the road
    assert np.allclose(vm.tire_loads(z, zdot), vm.Fg, atol=0.5)      # tire loads back to static


def test_vehicle_at_rest_stays_at_rest():
    vm = VerticalModel(sedan(), dt=0.01)
    for _ in range(100):
        vm.step(vm.road_force(np.zeros(4), np.zeros(4)))
    assert np.allclose(vm.q, 0.0) and np.allclose(vm.qdd, 0.0)
