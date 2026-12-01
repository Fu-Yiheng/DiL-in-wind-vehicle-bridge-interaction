"""Motion-cue compensation from identification to verification (Sections 3.3-3.6).

1. Identification: single-frequency commands are sent to a simulated platform
   (the vertical model of Eq. (25) plus measurement noise); the cabin amplitude is
   the least-squares sine fit at the command frequency, and Eq. (25) is fitted to
   the amplitude ratios.
2. Design: C(s) = B(s) L(s) / H(s) with the fitted H (Eq. 28).
3. Verification: a vertical cue with a VIV component (0.3 Hz) and a body-bounce
   component (2.4 Hz) is sent with and without the real-time compensator, which runs
   at a jittery loop period of 9-10 ms; the platform holds each command until the
   next one arrives. The cabin response is compared with the cue.
On the real simulator, step 1 uses the accelerometer in the cabin instead of the model.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import lsim  # noqa: E402

from dilwvb import (LATERAL, ROLL, VERTICAL, CueCompensator, PlatformModel, compensator_response,  # noqa: E402
                    fit_platform_model, sine_amplitude)
from dilwvb.cueing import AZ  # noqa: E402


def cabin_response(model: PlatformModel, t, command):
    """Cabin motion for a command history on the uniform time grid t, H(s) simulated in continuous time."""
    _, y, _ = lsim(model.transfer_function(), command, t)
    return y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(Path(__file__).with_name("output")), help="folder for the figure")
    args = parser.parse_args()
    rng = np.random.default_rng(1)

    # 1. identification from single-frequency tests on the simulated platform
    freqs = np.array([0.1, 0.15, 0.2, 0.25, 0.32, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
    ratios = []
    for f in freqs:
        t = np.arange(0.0, max(20.0 / f, 30.0), 0.01)
        A_in = 2.0                                                              # command amplitude [m/s^2]
        cmd = A_in * np.sin(2 * np.pi * f * t) * np.clip(t / 5.0, 0.0, 1.0)     # 5 s ramp
        cabin = cabin_response(VERTICAL, t, cmd) + 0.01 * rng.standard_normal(t.size)
        steady = t > 10.0
        ratios.append(sine_amplitude(t[steady], cabin[steady], f) / A_in)
    start = PlatformModel(k=1.0, f2=1.0, z2=0.7, f3=1.0, wn=VERTICAL.wn, zn=VERTICAL.zn, wb=VERTICAL.wb)
    fitted, err = fit_platform_model(freqs, ratios, start)
    print(f"fitted:     k = {fitted.k:.3f}, f2 = {fitted.f2:.3f} Hz, zeta2 = {fitted.z2:.3f}, "
          f"f3 = {fitted.f3:.3f} Hz (r.m.s. log error {100 * err:.1f} %)")
    print(f"simulated:  k = {VERTICAL.k:.3f}, f2 = {VERTICAL.f2:.3f} Hz, zeta2 = {VERTICAL.z2:.3f}, "
          f"f3 = {VERTICAL.f3:.3f} Hz")

    # 2-3. compensate a vertical cue at a jittery loop period and send it to the platform
    t = np.concatenate([[0.0], np.cumsum(rng.uniform(0.009, 0.010, 6000))])
    cue = 0.15 * np.sin(2 * np.pi * 0.3 * t) + 0.3 * np.sin(2 * np.pi * 2.4 * t)
    comp = CueCompensator(("vertical",), T0=0.0095, models={"vertical": fitted})
    command = np.array([comp(np.array([0.0, 0.0, a, 0.0, 0.0, 0.0]), tk)[AZ] for a, tk in zip(cue, t)])
    tg = np.arange(0.0, t[-1], 0.001)                     # fine grid; commands held between iterations
    hold = np.searchsorted(t, tg, side="right") - 1
    cue_g = cue[hold]
    with_comp = cabin_response(VERTICAL, tg, command[hold])
    without = cabin_response(VERTICAL, tg, cue_g)
    late = tg > 30.0
    rms = lambda a: float(np.sqrt(np.mean(a[late] ** 2)))  # noqa: E731
    print(f"cabin / cue r.m.s.: {rms(without) / rms(cue_g):.2f} without compensation, "
          f"{rms(with_comp) / rms(cue_g):.2f} with compensation")

    f = np.logspace(np.log10(0.03), 1, 400)
    fig, ax = plt.subplots(3, 1, figsize=(7, 9))
    ax[0].loglog(freqs, ratios, "o", ms=4, label="simulated tests")
    ax[0].loglog(f, np.abs(fitted.response(f)), label="fitted $H$, Eq. (25)")
    ax[0].loglog(f, np.abs(compensator_response(fitted, f)), label="$C = BL/H$, Eq. (28)")
    ax[0].set_ylabel("amplitude ratio")
    ax[0].legend()
    for model, name, fL in ((VERTICAL, "vertical", 4.0), (LATERAL, "lateral", 4.0), (ROLL, "roll", 2.0)):
        ax[1].semilogx(f, np.abs(compensator_response(model, f, fL=fL) * model.response(f)), label=name)
    ax[1].axhspan(0.95, 1.05, color="0.9")
    ax[1].set_ylim(0, 1.2)
    ax[1].set_xlabel("frequency [Hz]")
    ax[1].set_ylabel("predicted cabin / model")
    ax[1].legend()
    for a in ax[:2]:
        a.axvspan(0.18, 0.37, color="tab:orange", alpha=0.15, lw=0)
    show = (tg > 40.0) & (tg < 50.0)
    ax[2].plot(tg[show], cue_g[show], "k", lw=1.0, label="model cue")
    ax[2].plot(tg[show], without[show], lw=0.8, label="cabin, uncompensated")
    ax[2].plot(tg[show], with_comp[show], "--", lw=0.8, label="cabin, compensated")
    ax[2].set_xlabel("time [s]")
    ax[2].set_ylabel("$a_z$ [m/s$^2$]")
    ax[2].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "cue_compensation.png", dpi=150)
    print(f"figure written to {out / 'cue_compensation.png'}")


if __name__ == "__main__":
    main()
