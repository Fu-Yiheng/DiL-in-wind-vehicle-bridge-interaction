"""Motion cue, platform response and cue compensation (Sections 3.2-3.5).

The vehicle model gives the cue X_sim of Eqs. (23)-(24). The platform does not
reproduce it one to one: its own washout and actuator dynamics, measured with
single-frequency tests, give the command-to-cabin responses H(s), H_y(s), H_phi(s)
of Eqs. (25)-(27). Each channel is therefore sent through a compensator
C(s) = B(s) L(s) / H(s) (Eq. 28), so that the cabin follows B(s) L(s) times the
model cue: the high-pass B keeps the gain bounded at low frequency and the low-pass
L at high frequency. In real time the compensators are discretized by the bilinear
transform at the measured loop period.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

# Channels of X_sim = [a_x, a_y, a_z, r_x, r_y, r_z] (Eq. 23)
AX, AY, AZ, RX, RY, RZ = range(6)


def motion_cue(q, qdd, Y, Ydot, grade=0.0, ax=0.0):
    """Eq. (24): [a_x, a_y, a_z, r_x, r_y, r_z] from the vehicle states.

    a_y = d^2 e1/dt^2, a_z = d^2 z_v/dt^2 [m/s^2]; r_x = roll phi_v, r_y = pitch
    theta_v plus the grade angle theta_s of the static profile, r_z = heading error
    e2, all in rad (convert to the units the platform expects when sending).
    a_x = dv/dt is zero at constant speed.
    """
    return np.array([ax, Ydot[2], qdd[0], q[3], q[2] + grade, Y[3]])


# ---------------------------------------------------------------------------
# Platform response identified from single-frequency tests
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PlatformModel:
    """Command-to-cabin transfer function in the form of Eqs. (25)-(27).

    H(s) = k * W(s) * w2^2/(s^2 + 2 z2 w2 s + w2^2) * w3/(s + w3),
    W(s) = s^2/(s^2 + 2 zn wn s + wn^2) * s/(s + wb) for the vertical channel (Eq. 25),
    the same without the first-order factor (wb = 0) for the lateral channel (Eq. 26),
    and W = 1 (wn = 0) for the roll channel (Eq. 27). wn, zn and wb are the configured
    washout parameters [rad/s]; k, f2 [Hz], z2 and f3 [Hz] are fitted to the tests.
    """
    k: float
    f2: float
    z2: float
    f3: float
    wn: float = 0.0
    zn: float = 1.0
    wb: float = 0.0

    @property
    def has_washout(self) -> bool:
        return self.wn > 0.0

    def transfer_function(self):
        """Numerator and denominator coefficients of H(s), highest power first."""
        w2, w3 = 2.0 * np.pi * self.f2, 2.0 * np.pi * self.f3
        num = [self.k * w2 ** 2 * w3]
        den = np.polymul([1.0, 2.0 * self.z2 * w2, w2 ** 2], [1.0, w3])
        if self.has_washout:
            num = np.polymul(num, [1.0, 0.0, 0.0])
            den = np.polymul(den, [1.0, 2.0 * self.zn * self.wn, self.wn ** 2])
            if self.wb > 0.0:
                num = np.polymul(num, [1.0, 0.0])
                den = np.polymul(den, [1.0, self.wb])
        return np.asarray(num, dtype=float), np.asarray(den, dtype=float)

    def response(self, f):
        s = 2j * np.pi * np.asarray(f, dtype=float)
        w2, w3 = 2.0 * np.pi * self.f2, 2.0 * np.pi * self.f3
        H = self.k * w2 ** 2 / (s ** 2 + 2.0 * self.z2 * w2 * s + w2 ** 2) * w3 / (s + w3)
        if self.has_washout:
            H = H * s ** 2 / (s ** 2 + 2.0 * self.zn * self.wn * s + self.wn ** 2)
            if self.wb > 0.0:
                H = H * s / (s + self.wb)
        return H


# Fitted to the single-frequency tests of the simulator used in the paper (Section 3.4).
VERTICAL = PlatformModel(k=0.628563, f2=1.60306, z2=0.969765, f3=1.16131, wn=5.0, zn=1.0, wb=0.5)
LATERAL = PlatformModel(k=0.717494, f2=2.29713, z2=0.975137, f3=0.744447, wn=5.75, zn=1.0)
ROLL = PlatformModel(k=0.819102, f2=1.62432, z2=0.608022, f3=0.602124)


def butterworth_highpass3(f, fc):
    """Third-order Butterworth high-pass B(s) with cutoff fc [Hz]."""
    s, w = 2j * np.pi * np.asarray(f, dtype=float), 2.0 * np.pi * fc
    return s ** 3 / ((s + w) * (s ** 2 + w * s + w ** 2))


def butterworth_lowpass4(f, fc):
    """Fourth-order Butterworth low-pass L(s) with cutoff fc [Hz]."""
    s, w = 2j * np.pi * np.asarray(f, dtype=float), 2.0 * np.pi * fc
    return w ** 4 / ((s ** 2 + 2.0 * np.cos(3 * np.pi / 8) * w * s + w ** 2)
                     * (s ** 2 + 2.0 * np.cos(np.pi / 8) * w * s + w ** 2))


def target_response(model: PlatformModel, f, fB=0.1, fL=4.0):
    """B(s) L(s) for channels with washout, L(s) alone for the roll channel."""
    L = butterworth_lowpass4(f, fL)
    return butterworth_highpass3(f, fB) * L if model.has_washout else L


def compensator_response(model: PlatformModel, f, fB=0.1, fL=4.0):
    """C(s) = B(s) L(s) / H(s) (Eq. 28), or L(s) / H(s) for the roll channel."""
    return target_response(model, f, fB, fL) / model.response(f)


# ---------------------------------------------------------------------------
# Real-time compensator
# ---------------------------------------------------------------------------

class _Section:
    """(n2 s^2 + n1 s + n0) / (d2 s^2 + d1 s + d0), bilinear transform, transposed direct form II."""

    def __init__(self, num, den):
        self.num, self.den = num, den
        self.w1 = self.w2 = 0.0
        self.b = self.a = None

    def design(self, T):
        (n2, n1, n0), (d2, d1, d0) = self.num, self.den
        c = 2.0 / T
        if n2 == 0.0 and d2 == 0.0:               # first-order section
            A1 = d1 * c + d0
            self.b = ((n1 * c + n0) / A1, (n0 - n1 * c) / A1, 0.0)
            self.a = ((d0 - d1 * c) / A1, 0.0)
            return
        A0 = d2 * c * c + d1 * c + d0
        self.b = ((n2 * c * c + n1 * c + n0) / A0, 2.0 * (n0 - n2 * c * c) / A0, (n2 * c * c - n1 * c + n0) / A0)
        self.a = (2.0 * (d0 - d2 * c * c) / A0, (d2 * c * c - d1 * c + d0) / A0)

    def step(self, x):
        (b0, b1, b2), (a1, a2) = self.b, self.a
        y = b0 * x + self.w1
        self.w1 = b1 * x - a1 * y + self.w2
        self.w2 = b2 * x - a2 * y
        return y


class CompensationChannel:
    """C(s) of one channel as a cascade of sections times a gain, redesigned at every call
    for the current loop period. The command fades in over `fade` seconds after the first
    call and is clamped to +-limit as a safeguard."""

    def __init__(self, sections, gain, limit, fade=3.0):
        self.sections, self.gain, self.limit, self.fade = sections, gain, limit, fade
        self.t0 = None

    def step(self, target, t, T):
        if self.t0 is None:
            self.t0 = t
        u = target
        for sec in self.sections:
            sec.design(T)
            u = sec.step(u)
        cmd = self.gain * u
        if self.fade > 0.0 and t - self.t0 < self.fade:
            cmd *= (t - self.t0) / self.fade
        return min(max(cmd, -self.limit), self.limit)


def compensation_channel(model: PlatformModel, fB=0.1, fL=4.0, limit=50.0) -> CompensationChannel:
    """Factor C(s) of Eq. (28) into first- and second-order sections.

    With washout:  C = [(s^2+2 zn wn s+wn^2)/(s^2+wB s+wB^2)] [(s+wb)/(s+wB)]
                       [(s^2+2 z2 w2 s+w2^2)/D1(s)] [(s+w3)/D2(s)] * wL^4/(k w2^2 w3),
    the s^3 of B(s) cancelling the washout zeros of H(s); D1, D2 are the two quadratic
    factors of the Butterworth low-pass L(s). Without washout (roll) the first two
    sections are absent.
    """
    w2, w3, wB, wL = (2.0 * np.pi * f for f in (model.f2, model.f3, fB, fL))
    D1 = (1.0, 2.0 * np.cos(3 * np.pi / 8) * wL, wL ** 2)
    D2 = (1.0, 2.0 * np.cos(np.pi / 8) * wL, wL ** 2)
    sections = []
    if model.has_washout:
        sections.append(_Section((1.0, 2.0 * model.zn * model.wn, model.wn ** 2), (1.0, wB, wB ** 2)))
        sections.append(_Section((0.0, 1.0, model.wb), (0.0, 1.0, wB)))
    sections.append(_Section((1.0, 2.0 * model.z2 * w2, w2 ** 2), D1))
    sections.append(_Section((0.0, 1.0, w3), D2))
    return CompensationChannel(sections, wL ** 4 / (model.k * w2 ** 2 * w3), limit)


class LoopPeriod:
    """Running estimate of the loop period from the time stamps of the iterations."""

    def __init__(self, T0=0.01, alpha=0.02):
        self.T, self.alpha, self.t_prev = T0, alpha, None

    def update(self, t):
        if self.t_prev is not None:
            T_now = t - self.t_prev
            if 0.002 < T_now < 0.05:              # ignore stalls and duplicated stamps
                self.T += self.alpha * (T_now - self.T)
        self.t_prev = t
        return self.T


class CueCompensator:
    """Compensates the lateral, vertical and roll channels of X_sim (Section 3.5)."""

    def __init__(self, channels=("lateral", "vertical", "roll"), T0=0.01, models=None):
        models = models or {"lateral": LATERAL, "vertical": VERTICAL, "roll": ROLL}
        limits = {"lateral": 50.0, "vertical": 50.0, "roll": np.radians(10.0)}
        index = {"lateral": AY, "vertical": AZ, "roll": RX}
        self.period = LoopPeriod(T0)
        self.channels = {index[c]: compensation_channel(models[c], fL=2.0 if c == "roll" else 4.0,
                                                        limit=limits[c]) for c in channels}

    def __call__(self, cue, t):
        """Platform command for the model cue at time t [s]."""
        T = self.period.update(t)
        cmd = np.array(cue, dtype=float)
        for i, channel in self.channels.items():
            cmd[i] = channel.step(cue[i], t, T)
        return cmd


# ---------------------------------------------------------------------------
# Identification from single-frequency tests (Section 3.3)
# ---------------------------------------------------------------------------

def sine_amplitude(t, x, f):
    """Amplitude of the least-squares sine fit of x(t) at the frequency f (with an offset)."""
    t = np.asarray(t, dtype=float)
    w = 2.0 * np.pi * f
    basis = np.column_stack([np.sin(w * t), np.cos(w * t), np.ones_like(t)])
    (a, b, _), *_ = np.linalg.lstsq(basis, np.asarray(x, dtype=float), rcond=None)
    return float(np.hypot(a, b))


def fit_platform_model(f, R, template: PlatformModel):
    """Fit k, f2, z2 and f3 of a PlatformModel to measured amplitude ratios R(f).

    The washout parameters of `template` are kept fixed; the starting values of the
    fitted parameters are taken from `template`. Minimizes the logarithmic amplitude
    error. Returns (fitted model, r.m.s. logarithmic error).
    """
    from scipy.optimize import least_squares

    f = np.asarray(f, dtype=float)
    logR = np.log(np.asarray(R, dtype=float))

    def residual(p):
        model = replace(template, k=p[0], f2=p[1], z2=p[2], f3=p[3])
        return np.log(np.abs(model.response(f))) - logR

    p0 = [template.k, template.f2, template.z2, template.f3]
    sol = least_squares(residual, p0, bounds=([1e-3, 0.05, 0.05, 0.05], [10.0, 20.0, 5.0, 20.0]))
    model = replace(template, k=sol.x[0], f2=sol.x[1], z2=sol.x[2], f3=sol.x[3])
    return model, float(np.sqrt(np.mean(sol.fun ** 2)))
