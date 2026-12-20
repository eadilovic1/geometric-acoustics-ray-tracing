"""Capacity and producer-period screening only. Never estimates physical latency."""
import csv
from pathlib import Path
from statistics import mean

docs = Path(__file__).resolve().parents[1] / "docs"
with (docs / "faza-3-streaming-fft.csv").open() as source:
    measured = [r for r in csv.DictReader(source)
                if int(r["rep"]) > 0 and r["seconds"] == "5" and r["sources"] == "4"]
with (docs / "faza-7-latency.csv").open("w", newline="") as out:
    table = csv.writer(out)
    table.writerow(["block", "internal", "winmm", "period_ms", "capacity_ms",
                    "static_p99_mean_ms", "static_max_ms", "static_late", "live_device_test"])
    for block, internal, device in [(1024,4,3),(1024,3,3),(1024,4,2),(512,4,3),(256,4,3),(128,4,3)]:
        rows = [r for r in measured if int(r["block"]) == block]
        assert len(rows) == 3
        table.writerow([block, internal, device, round(block/48,3), round((internal+device)*block/48,3),
                        round(mean(float(r["p99_ms"]) for r in rows),3),
                        max(float(r["max_ms"]) for r in rows), sum(int(r["late"]) for r in rows),
                        "PHASE4_REFERENCE" if (block,internal,device)==(1024,4,3) else "NOT_RUN"])
