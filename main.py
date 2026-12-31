"""Run PPOA-DMD and PPOA-FTRL on the RouterBench routing problem."""

import argparse
import csv
import math
from pathlib import Path

from Utils.experiment import DELTA, EPSILON, SEEDS, evaluate, summarize


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("both", "dmd", "ftrl"), default="both")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument(
        "--epsilon", type=float, default=EPSILON, help="Privacy epsilon (default: %(default)s)",
    )
    parser.add_argument(
        "--delta", type=float, default=DELTA, help="Privacy delta (default: %(default)s)",
    )
    parser.add_argument(
        "--dmd-init", type=float, default=100,
        help="Initial PPOA-DMD dual price, between 0 and 400 (default: %(default)s)",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(
        s < 0 or s >= 2**32 for s in args.seeds
    ):
        parser.error("Use distinct seeds between 0 and 2^32 - 1.")
    if not math.isfinite(args.epsilon) or args.epsilon <= 0:
        parser.error("--epsilon must be finite and greater than 0.")
    if not 0 < args.delta < 1:
        parser.error("--delta must be between 0 and 1, exclusive.")
    if not 0 <= args.dmd_init <= 400:
        parser.error("--dmd-init must be between 0 and 400.")
    return args


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    per_seed = []
    summaries = []
    print(f"{'Algorithm':12} {'AVG':>10} {'CR':>10} {'Over budget':>15}")
    for short, name in (("dmd", "PPOA-DMD"), ("ftrl", "PPOA-FTRL")):
        if args.algorithm not in ("both", short):
            continue
        rows = evaluate(
            name, args.seeds, args.dmd_init, epsilon=args.epsilon, delta=args.delta,
        )
        stats = summarize(rows)
        per_seed.extend(rows)
        summaries.append(stats)
        violations = f"{stats['violating_episodes']}/{stats['episodes']}"
        print(f"{name:12} {stats['avg']:10.6f} {stats['cr']:10.6f} {violations:>15}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "per_seed.csv", per_seed)
    write_csv(args.output_dir / "summary.csv", summaries)
    print(f"Saved per_seed.csv and summary.csv in {args.output_dir}")


if __name__ == "__main__":
    main()
