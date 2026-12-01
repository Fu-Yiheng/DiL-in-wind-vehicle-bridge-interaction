import numpy as np

from dilwvb import AeroTable, Scenario, VIVField, run_crossing


def test_without_any_excitation_the_vehicle_stays_at_rest():
    # level smooth deck, no crosswind, and no aerodynamic coefficients (the vehicle's own
    # speed alone would otherwise load it through the relative wind of Eq. 8)
    no_aero = AeroTable(np.array([0.0, 180.0]), *(np.zeros(2) for _ in range(4)))
    rec = run_crossing(Scenario(deck=VIVField(0.0, 0.2, 4), U_mean=0.0, roughness_S0=0.0,
                                aero_table=no_aero, x_start=-850.0, x_end=-750.0))
    assert np.allclose(rec.q, 0.0) and np.allclose(rec.Y, 0.0) and np.allclose(rec.delta, 0.0)
    assert np.allclose(rec.Fz, rec.Fz[0]) and np.allclose(rec.Cf, rec.Cf[0])


def test_short_viv_crossing_is_bounded():
    rec = run_crossing(Scenario(deck=VIVField(0.1, 0.37, 4), x_start=-850.0, x_end=-600.0))
    n = rec.t.size
    assert rec.q.shape == (n, 13) and rec.cmd.shape == (n, 6)
    assert np.all(np.isfinite(rec.q)) and np.all(rec.Fz > 0.0)
    assert np.sqrt(np.mean(rec.qdd[:, 0] ** 2)) < 2.0
    assert np.max(np.abs(rec.Y[:, 1])) < 0.5               # the scripted driver keeps the lane
