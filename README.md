# Where is the robot?

At step 36 the robot is at `(4, 0)`, facing east. Its filter puts **52.6%** of the probability on a different square, `(3, 1)`. Give the model the next 44 readings and ask about step 36 again. It now puts **89.2%** on the correct square.

[**Try the interactive experiment**](https://victimpickle.github.io/robot-localization-hmm/) · [Inference code](localization/inference.py) · [Tests](tests/test_localization.py)

[![At step 36 the filter picks the wrong square. Smoothing concentrates the probability around the robot, shown in red.](docs/step-36.png)](https://victimpickle.github.io/robot-localization-hmm/)

Switch between **Filter** and **Smooth** without moving the slider. Then hide the beacon. With wall readings alone, two poses related by a half-turn of the entire room can look identical. The asymmetric beacon layout helps break that symmetry.

## Three different estimates

The state is a cell and a heading. Each command changes the state before the robot takes a reading. The prior at step zero is uniform unless supplied.

- **Filtering** estimates the current pose from the readings available so far.
- **Forward–backward smoothing** uses the entire recording to revise each pose distribution.
- **Viterbi** finds the most likely *connected sequence* of poses. Picking the most likely cell separately at each step can produce an impossible route.

The [motion model](localization/model.py) stores at most four outgoing edges per state and action. A forward command succeeds with probability 0.70, veers left or right with probability 0.125 each, and otherwise holds position. A blocked move keeps the resulting heading. A turn succeeds with probability 0.90. Beacon detection depends on Manhattan distance. The wall sensor reports a noisy class from 0 to 2.

All three algorithms work in log space. With a fixed beacon layout, each inference pass takes O(TS) time for T steps and S poses. Returning every distribution or storing Viterbi backpointers takes O(TS) space.

## How much does each sensor help?

The illustration follows one deliberately selected moment on an 8 × 5 grid. The benchmark below uses the original **4 × 5** world, 30 independent simulations of 100 steps, seeds 0–29. Every method gets the same trajectories. Masking a sensor removes its likelihood term.

| Estimate | Sensor input | Correct cell | Standard error | Mean distance |
| --- | --- | ---: | ---: | ---: |
| Filter | Motion only | 5.47% | 1.53 pp | 3.482 |
| Filter | Wall | 14.17% | 2.18 pp | 3.043 |
| Filter | Beacon | 23.53% | 2.61 pp | 2.645 |
| Filter | Both | 46.57% | 3.21 pp | 1.434 |
| Smoother | Both | 66.90% | 4.55 pp | 0.696 |
| Viterbi | Both | 62.97% | 4.54 pp | 0.884 |

For filtering and smoothing, sum over headings before choosing a cell. Ties at 12 decimal places go to the first cell in row-major order. For Viterbi, score the cell on the decoded path. Distance is Manhattan distance in cells. Step zero is excluded. Standard errors are computed across run accuracies, in percentage points.

The simulator and estimators share transition and sensor parameters. These numbers measure inference under that assumption. Real sensor drift and an unknown floor plan would require a different experiment.

## Reproduce the results

Use Python 3.10 or later. These numbers were measured with NumPy 1.26.4.

```sh
python -m pip install -r requirements.txt
python main.py --seed 0 --steps 100 --trials 30
python display.py
python -m unittest discover -s tests -v
```

Add `--json` to the benchmark for machine-readable results. The replay runs offline. Open [docs/index.html](docs/index.html) locally or generate a new run with `python display.py --seed 7 --steps 120 --no-open`. Use the arrows to step, space to play, and **Trace** to download the data.

### A regression worth keeping

The original decoder added a small constant before taking logarithms. A robot with a known starting point could then move during 40 consecutive stay commands if enough readings favored a different location. Try the [regression test](tests/test_localization.py) with this input.

```python
from localization import GridWorldHMM

model = GridWorldHMM(width=2, height=2)
prior = [1] + [0] * 15
path, score = model.viterbi("S" * 40, [(False, 1)] * 40, prior)
assert path == [0] * 41
```

Zero-probability moves are absent from the graph. If no reachable state can explain a reading, inference raises `ImpossibleObservation` with the failing step. Use `(None, 1)` for a missing beacon reading or `(None, None)` for a motion-only update.

The tests also enumerate every path in a two-cell world to check the posterior distributions and best path score. To run the optional browser checks and rebuild the published illustration, run the following after `python display.py`.

```sh
python -m pip install playwright
python -m playwright install chromium
python tests/check_replay.py
python display.py --no-open --output docs/index.html
python tests/render_figure.py
```
