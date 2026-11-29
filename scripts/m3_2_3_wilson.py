#!/usr/bin/env python3
"""Wilson 95% confidence intervals for the M3.2.3 per-group success counts."""
import math

rows = [
    ("offset_0mm/tilt_0deg", 10, 10),
    ("offset_0mm/tilt_3deg", 10, 7),
    ("offset_0mm/tilt_5deg", 10, 1),
    ("offset_3mm/tilt_0deg", 10, 10),
    ("offset_3mm/tilt_3deg", 10, 5),
    ("offset_3mm/tilt_5deg", 10, 1),
    ("offset_6mm/tilt_0deg", 10, 10),
    ("offset_6mm/tilt_3deg", 10, 4),
    ("offset_6mm/tilt_5deg", 10, 2),
    ("ALL", 90, 50),
]
z = 1.96
for name, n, k in rows:
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    print("%-22s %2d/%-2d rate=%.3f wilson95=[%.3f, %.3f]" % (name, k, n, p, max(0.0, centre - half), min(1.0, centre + half)))
