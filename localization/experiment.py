"""Paired experiments. Each sensor configuration sees the same underlying run."""

from dataclasses import dataclass

import numpy as np

from .inference import GridWorldHMM

MODES = ("both", "beacon", "wall", "none")


def mask(observations, mode):
    if mode not in MODES:
        raise ValueError(f"unknown sensor mode {mode!r}")
    return [
        (seen if mode in ("both", "beacon") else None,
         wall if mode in ("both", "wall") else None)
        for seen, wall in observations
    ]


@dataclass
class Run:
    model: GridWorldHMM
    states: list[int]
    actions: list[str]
    observations: list[tuple[bool, int]]

    @classmethod
    def simulate(cls, seed, steps, width=4, height=5):
        model = GridWorldHMM(width, height, seed=seed)
        return cls(model, *model.simulate_trajectory(steps))

    def estimate(self, mode, smooth=False):
        readings = mask(self.observations, mode)
        infer = self.model.smooth if smooth else self.model.forward_filter
        beliefs = infer(self.actions, readings)
        # Symmetric positions can differ by roundoff. Resolve ties in row-major
        # order at the same precision in the benchmark and browser.
        return np.array([self.model.position_grid(b).ravel() for b in beliefs]).round(12)

    def errors(self, cells):
        """Manhattan distance to truth, excluding the unobserved initial step."""
        width = self.model.W
        truth = np.asarray(self.states) % (width * self.model.H)
        dy = abs(truth // width - cells // width)
        dx = abs(truth % width - cells % width)
        return (dx + dy)[1:]


def benchmark(seed, trials, steps, width=4, height=5):
    """Report means over equal-length runs, and standard errors across runs."""
    scores = {f"filter/{mode}": [] for mode in MODES}
    scores.update({"smooth/both": [], "viterbi/both": []})
    for trial in range(seed, seed + trials):
        run = Run.simulate(trial, steps, width, height)
        for mode in MODES:
            cells = run.estimate(mode).argmax(axis=1)
            scores[f"filter/{mode}"].append(run.errors(cells))
        smoothed = run.estimate("both", smooth=True).argmax(axis=1)
        scores["smooth/both"].append(run.errors(smoothed))
        path, _ = run.model.viterbi(run.actions, run.observations)
        scores["viterbi/both"].append(run.errors(np.array(path) % (width * height)))

    rows = []
    for method, errors in scores.items():
        hits = (np.array(errors) == 0).mean(axis=1)
        rows.append({
            "method": method,
            "accuracy": float(hits.mean()),
            "accuracy_se": float(hits.std(ddof=1) / np.sqrt(trials)) if trials > 1 else None,
            "mean_distance": float(np.mean(errors)),
        })
    return rows
