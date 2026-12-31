"""Run a reproducible localization benchmark or import GridWorldHMM as before."""

import argparse
import json

from localization import GridWorldHMM
from localization.experiment import benchmark

__all__ = ["GridWorldHMM"]


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trials", type=positive, default=30)
    parser.add_argument("--steps", type=positive, default=100)
    parser.add_argument("--width", type=positive, default=4)
    parser.add_argument("--height", type=positive, default=5)
    parser.add_argument("--json", action="store_true", help="emit machine-readable results")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    settings = vars(args).copy()
    settings.pop("json")
    results = benchmark(**settings)
    if args.json:
        print(json.dumps({"settings": settings, "results": results}, indent=2))
        return
    print(f"{args.width}x{args.height} | {args.trials} runs x {args.steps} steps | seed {args.seed}")
    print(f"{'Method/sensors':18} {'Cell hit':>9} {'Std err':>9} {'Distance':>10}")
    for row in results:
        error = row["accuracy_se"]
        se = "n/a" if error is None else f"{error:.2%}"
        print(f"{row['method']:18} {row['accuracy']:9.2%} {se:>9} {row['mean_distance']:10.3f}")


if __name__ == "__main__":
    main()
