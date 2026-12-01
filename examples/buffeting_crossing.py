"""Crossing under buffeting, with the discrete deck field of case B3 of the paper.

The deck displacement is the monitoring-derived field in data/buffeting_field_B3.npz
(Section 2.3.2), applied through Eqs. (20)-(22); crosswind with a mean of 17 m/s and
20 % turbulence; sedan at 23 m/s. A lane-keeping law stands in for the human driver,
so the results are of the same kind as those of the experiment (Figs. 15 and 16), not
the same numbers.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dilwvb import DiscreteField, Scenario, max_stiffness_reduction, run_crossing, sedan  # noqa: E402

FIELD = Path(__file__).resolve().parents[1] / "data" / "buffeting_field_B3.npz"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(Path(__file__).with_name("output")), help="folder for the figure")
    parser.add_argument("--field", default=str(FIELD), help="deck field (.npz with s, t, y)")
    args = parser.parse_args()

    deck = DiscreteField.load(args.field)
    rec = run_crossing(Scenario(deck=deck, speed=23.0, U_mean=17.0, Iu=0.20))
    w = rec.window()
    rms = lambda a: float(np.sqrt(np.mean(a ** 2)))  # noqa: E731
    print(f"r.m.s. deck input at the FL wheel          {rms(rec.z_in[w, 0] - rec.z_in[w, 0].mean()):.3f} m")
    print(f"r.m.s. vertical acceleration of the body  {rms(rec.qdd[w, 0]):.2f} m/s^2")
    print(f"largest reduction of C_f (Table 2)         {max_stiffness_reduction(rec.Cf[w]):.1f} %")

    fig, ax = plt.subplots(5, 1, figsize=(7, 10), sharex=True,
                           gridspec_kw={"height_ratios": [1.6, 1, 1, 1, 1]})
    t_max = rec.t[-1]
    k = deck.t <= t_max
    im = ax[0].pcolormesh(deck.s + deck.x0, deck.t[k][::4], deck.Y[k][::4], shading="auto",
                          cmap="RdBu_r", vmin=-0.25, vmax=0.25)
    ax[0].plot(rec.x + sedan().lf, rec.t, "k", lw=1.0, label="FL wheel")
    ax[0].legend(loc="upper left")
    ax[0].set_ylabel("time [s]")
    fig.colorbar(im, ax=ax[0], label="deck displacement [m]", pad=0.01)
    ax[1].plot(rec.x, rec.z_in[:, 0], lw=0.8)
    ax[1].set_ylabel("deck input\nFL wheel [m]")
    ax[2].plot(rec.x, rec.qdd[:, 0], lw=0.6)
    ax[2].set_ylabel("$a_z$ [m/s$^2$]")
    ax[3].plot(rec.x, rec.Fz[:, 0] / 1e3, lw=0.6, label="FL")
    ax[3].plot(rec.x, rec.Fz[:, 2] / 1e3, lw=0.6, label="FR")
    ax[3].set_ylabel("$F_z$ [kN]")
    ax[3].legend(loc="lower right", ncol=2)
    ax[4].plot(rec.x, np.degrees(rec.delta), lw=0.8, label=r"$\delta$ [deg]")
    ax[4].plot(rec.x, rec.Y[:, 1], lw=0.8, label="$e_1$ [m]")
    ax[4].legend(loc="upper right", ncol=2)
    ax[4].set_xlabel("position of the vehicle $x$ [m]")
    for a in ax[1:]:
        a.axvspan(-825, 825, color="0.93", zorder=0)
    fig.tight_layout()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "buffeting_crossing.png", dpi=150)
    print(f"figure written to {out / 'buffeting_crossing.png'}")


if __name__ == "__main__":
    main()
