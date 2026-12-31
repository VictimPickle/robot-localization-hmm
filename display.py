"""Build a portable, offline replay of a simulated run."""

import argparse
import json
import webbrowser
from pathlib import Path

from localization.experiment import MODES, Run, mask
from main import positive

WEB = Path(__file__).parent / "web"


def replay_data(seed=0, steps=80):
    run = Run.simulate(seed, steps, width=8, height=5)
    world = run.model
    modes = {}
    for mode in MODES:
        path, _ = world.viterbi(run.actions, mask(run.observations, mode))
        modes[mode] = {
            "filter": run.estimate(mode).tolist(),
            "smooth": run.estimate(mode, smooth=True).tolist(),
            "path": [world.state_to_tuple(s) for s in path],
        }
    return {
        "seed": seed,
        "width": world.W,
        "height": world.H,
        "beacons": world.beacons,
        "truth": [world.state_to_tuple(s) for s in run.states],
        "actions": run.actions,
        "readings": run.observations,
        "modes": modes,
    }


def render(data):
    template = (WEB / "replay.html").read_text(encoding="utf-8")
    return (template.replace("/* STYLES */", (WEB / "style.css").read_text(encoding="utf-8"))
            .replace("/* SCRIPT */", (WEB / "replay.js").read_text(encoding="utf-8"))
            .replace("/* DATA */", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=positive, default=80)
    parser.add_argument("--output", type=Path, default=Path("output/replay.html"))
    parser.add_argument("--no-open", action="store_true", help="generate without launching a browser")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    output = args.output.resolve()
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(render(replay_data(args.seed, args.steps)), encoding="utf-8", newline="\n")
    print(output)
    if not args.no_open:
        webbrowser.open(output.as_uri())


if __name__ == "__main__":
    main()
