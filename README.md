# Driver-in-the-loop wind–vehicle–bridge simulation

[![tests](https://github.com/Fu-Yiheng/DiL-in-wind-vehicle-bridge-interaction/actions/workflows/tests.yml/badge.svg)](https://github.com/Fu-Yiheng/DiL-in-wind-vehicle-bridge-interaction/actions/workflows/tests.yml)

Reference implementation of the method in

> Y. Fu, L. Zhao, F. Wu, J. Li, W. Cui, H. Ye, Y. Fang. *Bridging Structural Dynamics and Driver Response:
> A Real-Time Virtual Driving Platform for Wind-Excited Long-Span Bridges* (in preparation).

A human driver steers a vehicle across a wind-excited long-span bridge in a driving
simulator on a six-degree-of-freedom motion platform. In every iteration of the real-time
loop

1. the deck motion is evaluated at the four moving tire contact points;
2. a 13-DOF vertical vehicle model computes the body motion and the tire normal loads;
3. the tire loads set the cornering stiffness of a lateral (bicycle) model, which is driven
   by the driver's steering and the crosswind loads;
4. the vehicle motion is sent to the motion platform through compensation filters that
   undo the attenuation of the platform's own washout and actuators.

<p align="center">
  <img src="docs/fig1_architecture.png" width="520"
       alt="Architecture of the driver-in-the-loop simulation system">
</p>
<p align="center"><em>Architecture of the driver-in-the-loop simulation system (Fig. 1 of the paper).</em></p>

This repository shows how each of these steps is computed, so that the approach can be
built on other simulators and platforms. It is not the software that ran the experiments:
every model is implemented in plain Python and runs offline, with a prescribed vehicle
speed and a lane-keeping law in place of the human driver; the real-time loop, which
depends on the simulator and the platform, is written as pseudocode in
[docs/realtime_loop.md](docs/realtime_loop.md). Fed with the simulator states recorded in
the experiments of the paper, the vehicle model, tire loads, cornering stiffness and
compensated platform commands computed here agree with the recorded ones to the
precision of the logs.

## Quick start

Python 3.11 or later.

```bash
git clone https://github.com/Fu-Yiheng/DiL-in-wind-vehicle-bridge-interaction.git
cd DiL-in-wind-vehicle-bridge-interaction
python -m pip install -e ".[examples]"
python examples/viv_crossing.py         # crossing under VIV, like case V6
python examples/buffeting_crossing.py   # crossing over the buffeting field of case B3
python examples/cue_compensation.py     # platform identification, compensation and check
```

Each example takes a few seconds, prints a few results and writes a figure to
`examples/output/`. To run the tests, which also run the three examples:

```bash
python -m pip install -e ".[test]"
python -m pytest
```

## Where each part of the paper is

Equation numbers follow the manuscript version of November 2026.

| Paper | Code (`src/dilwvb/`) |
|---|---|
| Section 2.2, Eqs. (2)–(4), Appendices A.1, A.2: 13-DOF vertical subsystem, tire normal loads | `vehicle.py` |
| Eqs. (5), (6), Fig. 3: load-dependent cornering stiffness; its largest reduction ΔC<sub>f</sub><sup>max</sup> in Table 2 | `tire.py` |
| Eqs. (7), (9)–(11), Appendix A.3: lateral subsystem | `lateral.py` |
| Eq. (8): wind loads on the vehicle | `aero.py` |
| Section 2.3.1, Eqs. (12)–(15): VIV input at the wheels | `deck.py`: `VIVField`, `wheel_input` |
| Section 2.3.2, Eqs. (20)–(22): discrete deck field | `deck.py`: `DiscreteField` |
| Algorithm 1 | `simulation.py` (offline), [docs/realtime_loop.md](docs/realtime_loop.md) (real time) |
| Section 3.2, Eqs. (23), (24): motion cue | `cueing.py`: `motion_cue` |
| Sections 3.3, 3.4, Eqs. (25)–(27): platform response from single-frequency tests | `cueing.py`: `PlatformModel`, `sine_amplitude`, `fit_platform_model` |
| Section 3.5, Eq. (28): motion-cue compensation | `cueing.py`: `compensator_response`, `CueCompensator` |

The vehicle parameters (`vehicle.sedan`), the tire table (`tire.py`), the aerodynamic
coefficients (`aero.demo_table`) and the platform models (`cueing.VERTICAL`, `LATERAL`,
`ROLL`) are those of the paper's demonstrations. The platform models describe that
simulator only; identify the response of another one as in `examples/cue_compensation.py`.

## Data

`data/buffeting_field_B3.npz` is the monitoring-derived deck displacement field of case B3
(see [data/README.md](data/README.md)).

## Licence and citation

MIT licence (see [LICENSE](LICENSE)). If you use this code, please cite the paper above.
