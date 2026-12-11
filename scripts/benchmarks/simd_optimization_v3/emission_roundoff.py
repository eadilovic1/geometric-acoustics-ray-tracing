"""Quantify round-off of the unwrapped single-precision omni angle."""
import csv
from pathlib import Path
import numpy as np

out = Path(__file__).resolve().parents[3] / "build/benchmark-results/simd_optimization_v3/emission-roundoff.csv"
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", encoding="utf-8", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["rays", "median_phase_error_rad", "p95_phase_error_rad", "max_phase_error_rad"])
    for n in (50000, 100000, 250000, 500000, 1000000):
        i = np.arange(n, dtype=np.float64)
        exact = (i * ((1.0 + np.sqrt(5.0)) / 2.0) % 1.0) * (2.0 * np.pi)
        coarse = (np.float32(np.pi) * (np.float32(1.0) + np.sqrt(np.float32(5.0)))
                  * i.astype(np.float32)).astype(np.float64)
        error = np.abs((coarse - exact + np.pi) % (2.0 * np.pi) - np.pi)
        writer.writerow([n, np.median(error), np.percentile(error, 95), np.max(error)])
