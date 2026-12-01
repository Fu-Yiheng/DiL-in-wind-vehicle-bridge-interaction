# Buffeting deck field of case B3

`buffeting_field_B3.npz` is the discrete vertical displacement field of the main span
used in case B3 of the paper. It was reconstructed from the vertical deck accelerations
recorded by the structural health monitoring system of the Xihoumen Bridge (Section 2.3.2
of the paper) and contains only the fluctuating displacement; components below 0.05 Hz
are removed.

| array | shape | content |
|---|---|---|
| `s` | (331,) | position along the main span measured from the first tower, 0–1650 m, every 5 m |
| `t` | (12001,) | time, 0–600 s, every 0.05 s |
| `y` | (12001, 331) | vertical deck displacement [m], float32; zero at both towers |

```python
from dilwvb import DiscreteField
deck = DiscreteField.load("data/buffeting_field_B3.npz", x0=-825.0)   # x0: world position of s = 0
y, dy_dx, dy_dt = deck.evaluate([-100.0, 0.0, 100.0], t=12.5)
```

Any other space–time field (from a numerical buffeting analysis, for instance) can be
used in the same way once it is stored with the same three arrays.
