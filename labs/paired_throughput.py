"""Compare matched steady-state windows. Run with Python 3.10+ and no GPU."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def compare(path, gpus):
    if gpus < 1:
        raise ValueError("gpus must be positive")
    windows = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            window, arm = row["window"], row["arm"]
            step = int(row["step"])
            fingerprint = row["batch_id"]
            tokens, seconds = int(row["tokens"]), float(row["seconds"])
            if not window or not fingerprint or arm not in ("baseline", "candidate"):
                raise ValueError(f"invalid window, arm or batch ID on step {step}")
            if step < 1 or tokens < 1 or not math.isfinite(seconds) or seconds <= 0:
                raise ValueError(f"invalid measurement in {window}/{arm}/{step}")
            steps = windows[window].setdefault(arm, {})
            if step in steps:
                raise ValueError(f"duplicate step in {window}/{arm}/{step}")
            steps[step] = (fingerprint, tokens, seconds)

    if not windows:
        raise ValueError("empty measurement file")
    results = {}
    for window, arms in windows.items():
        if set(arms) != {"baseline", "candidate"}:
            raise ValueError(f"missing comparison arm in {window}")
        base, candidate = arms["baseline"], arms["candidate"]
        if base.keys() != candidate.keys():
            raise ValueError(f"step numbers differ in {window}")
        for step in base:
            if base[step][:2] != candidate[step][:2]:
                raise ValueError(f"batch ID or token count differs in {window}/{step}")
        tokens = sum(item[1] for item in base.values())
        rates = [tokens / sum(item[2] for item in arm.values()) / gpus
                 for arm in (base, candidate)]
        results[window] = (len(base), *rates)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path)
    parser.add_argument("--gpus", type=int, required=True, help="GPU count in each run")
    args = parser.parse_args()
    try:
        results = compare(args.csv_file, args.gpus)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"Invalid comparison: {error}\n")
    print("window       steps    baseline   candidate    change  (tokens/s/GPU)")
    for name, (steps, baseline, candidate) in results.items():
        change = candidate / baseline - 1
        print(f"{name:<12} {steps:>5} {baseline:>11.1f} {candidate:>11.1f} {change:>+9.1%}")
