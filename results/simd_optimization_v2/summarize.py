"""Summarize individual phase samples and their paired sum, in milliseconds."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev


def read_samples(path):
    cases = defaultdict(lambda: defaultdict(dict))
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            key = (row["variant"], int(row["threads"]), int(row["rays"]))
            samples = cases[key][row["phase"]]
            repeat = int(row["repeat"])
            if repeat in samples:
                raise ValueError(f"Repeated sample key in {path}: {key}, {row['phase']}, {repeat}")
            samples[repeat] = float(row["ms"])
    return cases


def summarize(path, writer):
    for (variant, threads, rays), phases in read_samples(path).items():
        repeats = phases["trace"].keys()
        expected = {"geometry", "bvh_build", "trace", "rir", "convolve"}
        if expected == phases.keys() and all(samples.keys() == repeats for samples in phases.values()):
            phases["total"] = {
                i: sum(samples[i] for samples in phases.values()) for i in repeats
            }
        for phase, times in phases.items():
            samples = list(times.values())
            average = mean(samples)
            writer.writerow([path.name, variant, threads, rays, phase, len(samples),
                             average, median(samples), stdev(samples) if len(samples) > 1 else "",
                             min(samples), max(samples),
                             1000 * rays / average if phase in {"trace", "total"} and average else ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "variant", "threads", "rays", "phase", "n", "mean_ms",
                         "median_ms", "sample_stddev_ms", "min_ms", "max_ms", "rays_per_sec"])
        for path in args.samples:
            summarize(path, writer)


if __name__ == "__main__":
    main()
