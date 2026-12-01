import numpy as np

from dilwvb.cueing import (AY, AZ, LATERAL, ROLL, RX, RY, RZ, VERTICAL, CueCompensator, LoopPeriod,
                           PlatformModel, compensation_channel, compensator_response, fit_platform_model,
                           motion_cue, sine_amplitude)


def test_motion_cue_follows_eq_24():
    q, qdd, Y, Ydot = np.arange(13) * 0.1, np.arange(13) * 1.0, np.arange(5) * 0.01, np.arange(5) * 2.0
    cue = motion_cue(q, qdd, Y, Ydot, grade=0.02)
    assert cue[AY] == Ydot[2] and cue[AZ] == qdd[0]
    assert cue[RX] == q[3] and np.isclose(cue[RY], q[2] + 0.02) and cue[RZ] == Y[3]


def test_transfer_function_matches_the_frequency_response():
    f = np.logspace(-2, 1, 50)
    for model in (VERTICAL, LATERAL, ROLL):
        num, den = model.transfer_function()
        s = 2j * np.pi * f
        assert np.allclose(np.polyval(num, s) / np.polyval(den, s), model.response(f), rtol=1e-10)


def test_predicted_cabin_to_model_ratio_bands():
    # Section 3.5: within 5 % of unity over 0.15-3 Hz (vertical, lateral) and up to 1.5 Hz (roll)
    f = np.linspace(0.15, 3.0, 300)
    for model in (VERTICAL, LATERAL):
        ratio = np.abs(compensator_response(model, f) * model.response(f))
        assert np.all(np.abs(ratio - 1.0) < 0.05)
    f = np.linspace(0.01, 1.5, 300)
    ratio = np.abs(compensator_response(ROLL, f, fL=2.0) * ROLL.response(f))
    assert np.all(np.abs(ratio - 1.0) < 0.05)


def _discrete_gain(model, f, periods):
    """Gain of the real-time compensator for a sine sampled at the given loop periods."""
    channel = compensation_channel(model, limit=1e9)
    clock = LoopPeriod(T0=float(np.mean(periods)))
    t = np.concatenate([[0.0], np.cumsum(periods)])
    y = np.array([channel.step(np.sin(2 * np.pi * f * ti), ti, clock.update(ti)) for ti in t])
    late = t > t[-1] / 2
    return sine_amplitude(t[late], y[late], f)


def test_real_time_compensator_matches_the_continuous_design():
    rng = np.random.default_rng(0)
    for f in (0.1, 0.2, 0.37, 1.0, 2.5):
        n = int(60.0 / f / 0.01)
        exact = abs(compensator_response(VERTICAL, f))
        assert abs(_discrete_gain(VERTICAL, f, np.full(n, 0.01)) / exact - 1.0) < 0.02
        assert abs(_discrete_gain(VERTICAL, f, rng.uniform(0.009, 0.010, n)) / exact - 1.0) < 0.02


def test_compensator_fades_in_and_respects_the_limit():
    comp = CueCompensator(("vertical",), T0=0.01)
    cue = np.zeros(6)
    cue[AZ] = 100.0                                       # unrealistically large cue
    cmds = [comp(cue, k * 0.01)[AZ] for k in range(1000)]
    assert cmds[0] == 0.0
    assert max(abs(c) for c in cmds) <= 50.0


def test_fit_recovers_the_amplitude_response():
    f = np.array([0.1, 0.15, 0.2, 0.25, 0.32, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
    R = np.abs(VERTICAL.response(f))
    start = PlatformModel(k=1.0, f2=1.0, z2=0.7, f3=1.0, wn=VERTICAL.wn, zn=VERTICAL.zn, wb=VERTICAL.wb)
    fitted, err = fit_platform_model(f, R, start)
    assert err < 1e-3
    fine = np.logspace(-1, np.log10(4.0), 100)
    assert np.allclose(np.abs(fitted.response(fine)), np.abs(VERTICAL.response(fine)), rtol=5e-3)


def test_sine_amplitude():
    t = np.arange(0.0, 20.0, 0.02)
    assert np.isclose(sine_amplitude(t, 0.3 + 1.7 * np.sin(2 * np.pi * 0.5 * t + 0.4), 0.5), 1.7)
