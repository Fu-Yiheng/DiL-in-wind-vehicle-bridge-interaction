"""Crossing under vortex-induced vibration, set up like case V6 of the paper.

Deck: VIV of Eq. (12) with A = 0.10 m, f = 0.37 Hz and n = 4 over the 1650 m main span;
crosswind with a mean of 8 m/s and 10 % turbulence; sedan at 20 m/s. A lane-keeping
law stands in for the human driver, so the results are of the same kind as those of
the experiment (Figs. 13 and 14, Table 2), not the same numbers.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dilwvb import Scenario, VIVField, max_stiffness_reduction, run_crossing  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(Path(__file__).with_name("output")), help="folder for the figure")
    args = parser.parse_args()

    rec = run_crossing(Scenario(deck=VIVField(A=0.10, f=0.37, n=4), speed=20.0, U_mean=8.0, Iu=0.10))
    w = rec.window()                       # vehicle on the main span
    rms = lambda a: float(np.sqrt(np.mean(a ** 2)))  # noqa: E731
    print(f"r.m.s. vertical acceleration of the body  {rms(rec.qdd[w, 0]):.2f} m/s^2")
    print(f"r.m.s. compensated vertical command        {rms(rec.cmd[w, 2]):.2f} m/s^2")
    print(f"largest reduction of C_f (Table 2)         {max_stiffness_reduction(rec.Cf[w]):.1f} %")

    x = rec.x
    fig, ax = plt.subplots(5, 1, figsize=(7, 9), sharex=True)
    ax[0].plot(x, rec.z_in[:, 0], lw=0.8)
    ax[0].set_ylabel("deck input\nFL wheel [m]")
    ax[1].plot(x, rec.qdd[:, 0], lw=0.6)
    ax[1].set_ylabel("$a_z$ [m/s$^2$]")
    ax[2].plot(x, rec.Fz[:, 0] / 1e3, lw=0.6, label="FL")
    ax[2].plot(x, rec.Fz[:, 2] / 1e3, lw=0.6, label="FR")
    ax[2].set_ylabel("$F_z$ [kN]")
    ax[2].legend(loc="lower right", ncol=2)
    ax[3].plot(x, rec.Cf / 1e3, lw=0.6)
    ax[3].set_ylabel("$C_f$ [kN/rad]")
    ax[4].plot(x, np.degrees(rec.delta), lw=0.8, label=r"$\delta$ [deg]")
    ax[4].plot(x, rec.Y[:, 1], lw=0.8, label="$e_1$ [m]")
    ax[4].legend(loc="upper right", ncol=2)
    ax[4].set_xlabel("position of the vehicle $x$ [m]")
    for a in ax:
        a.axvspan(-825, 825, color="0.93", zorder=0)
    fig.tight_layout()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "viv_crossing.png", dpi=150)
    print(f"figure written to {out / 'viv_crossing.png'}")


if __name__ == "__main__":
    main()
