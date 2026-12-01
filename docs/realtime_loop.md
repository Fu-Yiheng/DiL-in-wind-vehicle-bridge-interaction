# The real-time loop with a driving simulator and a motion platform

The package `dilwvb` contains every computation of the loop. On a driving simulator
the same computations run once per loop iteration, with the vehicle position and speed
taken from the simulator, the steering angle from the human driver, and the motion cue
sent to the motion platform. How the simulator and the platform are reached depends on
their software, so this part is given as pseudocode; the names are those of the package.

## Exchanged signals

| from → to | signal |
|---|---|
| simulator → solver | position of the vehicle along the bridge `x` [m], speed `v` [m/s] |
| driver (through the simulator) → solver | steering angle `δ` (front-wheel angle) [rad] |
| solver → motion platform | `X_sim` of Eq. (23): specific forces `a_x, a_y, a_z` [m/s²] and angles `r_x, r_y, r_z` [deg] |

## Loop (Algorithm 1)

```text
initialise
    deck  ← VIVField(A, f, n)  or  DiscreteField.load(file)         # Section 2.3
    rough ← Roughness(...);  wind ← Crosswind(U, I_u, ...)
    vert  ← VerticalModel(vehicle, Δt);  lat ← LateralModel(vehicle, Δt)   # Section 2.2
    comp  ← CueCompensator(("lateral", "vertical", "roll"))           # Section 3.5
    x, v  ← simulator.read()
    vert.place_on_road(wheel_input(deck, rough, wheels(x), 0, v).z)
    t0 ← clock();  next ← t0

repeat every Δt (10 ms):
    x, v, δ  ← simulator.read()                                      # steps 3 and 9
    t        ← clock() − t0                     # the deck moves in wall-clock time
    x_i      ← x + (l_f, −l_r, l_f, −l_r)       # contact points FL, RL, FR, RR
    z_r, ż_r ← wheel_input(deck, rough, x_i, t, v)                   # step 4: Eqs. (13)–(15) or (20)–(22)
    F_s, M_s, Q ← wind_loads(wind(x, t), v, table)                   # Eq. (8)
    vert.step(vert.road_force(z_r, ż_r) + Q)                         # step 5: Eq. (3)
    F_z      ← vert.tire_loads(z_r, ż_r)                             # Eq. (4)
    C_f, C_r ← axle_stiffness(cornering_stiffness(F_z))              # steps 6–7: Eqs. (5)–(6)
    Y, Ẏ     ← lat.step(C_f, C_r, v, δ, F_s, M_s)                    # steps 8 and 10: Eq. (10)
    cue      ← motion_cue(vert.q, vert.qdd, Y, Ẏ, θ_s(x))            # Eqs. (23)–(24)
    cmd      ← comp(cue, t)                     # Eq. (28) at the measured loop period
    platform.send(cmd)                          # angles converted to degrees
    log(t, x, v, δ, z_r, ż_r, vert.q, vert.qdd, F_z, C_f, C_r, Y, cue, cmd)
    next ← next + Δt;  if clock() > next: next ← clock()   # an overrun is not caught up
    sleep until next
```

`examples/*.py` run the same sequence offline (`dilwvb.simulation.run_crossing`), with a
prescribed speed and a lane-keeping law in place of the driver.

## Points that matter in real time

* **Time base.** The vehicle model advances by `Δt` per iteration while the deck moves in
  wall-clock time, so the loop period must equal `Δt`. Wait until the next tick of a fixed
  cadence rather than pausing for a fixed time after each iteration; with a fixed pause
  the period becomes the pause plus the computing time, and the model runs faster than
  the deck.
* **Cost.** One iteration is a 13 × 13 linear solve with a constant matrix, a few table
  look-ups, a 5-state Runge–Kutta step and three filters, which takes far less than 10 ms
  in a compiled language.
* **Compensation at the actual period.** The loop period jitters by about a millisecond on
  a desktop operating system. `CueCompensator` keeps a running estimate of the period from
  the time stamps and redesigns the bilinear filters with it at every iteration.
* **Static vertical profile.** Keep the vertical curve of the bridge out of the wheel input
  (it would lift the body by metres, far beyond the platform stroke) and add its grade
  angle `θ_s` to the pitch command (Eq. 24b).
* **Platform limits.** The compensator gain is large at low frequency (for the vertical
  channel of the paper, `|C|` ≈ 100 near 0.08 Hz and 36 at 0.18 Hz). The fade-in at the
  start and the clamp in `CompensationChannel` are safeguards only; the deck motion itself
  has to fit the stroke and velocity limits of the platform (for the platform of the
  paper, `A ≤ 0.25 m` and `2πfA ≤ 0.25 m/s`).

## Identifying the platform response (Sections 3.3–3.4)

The models `VERTICAL`, `LATERAL` and `ROLL` in `dilwvb.cueing` belong to the simulator of
the paper. For another simulator, measure its own:

```text
for each channel (vertical acceleration, lateral acceleration, roll angle):
    for each frequency f and amplitude A_in of the test plan:
        command A_in · sin(2π f t) on this channel only, with ramps at both ends
        record the cabin motion with an IMU fixed to the cabin
        A_out   ← sine_amplitude(t, cabin, f) over the steady part
        R(f)    ← A_out / A_in
    keep the washout parameters configured in the platform software,
    fit the gain and the low-pass factors:  H ← fit_platform_model(f, R, template)   # Eqs. (25)–(27)
design the compensators C = B L / H (Eq. 28) from the fitted models
repeat some tests with compensated commands: the cabin amplitude should equal the target
```

For the roll channel, take the cabin roll angle from the accelerometer tilt at the lowest
frequencies (0.1 Hz and below) and from the angular rate divided by `2πf` above.
`examples/cue_compensation.py` runs this procedure on a simulated platform.
