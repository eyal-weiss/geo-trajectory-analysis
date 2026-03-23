#!/usr/bin/env python3
"""
Example: Replicating the Dimona missile trajectory analysis.

This synthetic test simulates the scenario analyzed in Yaniv Erlich's
OSINT thread — an Iranian ballistic missile targeting the Dimona area
in southern Israel.

We compute what two observers near the target area WOULD see if the
missile came from a known airbase, add realistic measurement noise,
and check whether the analysis correctly identifies the launch origin.

All coordinates are approximate and publicly available.
"""

import sys
import os
import numpy as np

# Add parent directory to path so we can import the module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trajectory_analysis import (
    Observer, analyze_missile_trajectory,
    haversine_distance, initial_bearing, terminal_angle_for_range
)


def main():
    # ── Target and known sites ──────────────────────────────────
    TARGET = (31.07, 35.21)  # Dimona area, Israel
    LAUNCH_SITE = (31.90, 54.27)  # Yazd airbase area, Iran

    KNOWN_SITES = {
        'Yazd Airbase': (31.90, 54.27),
        'Isfahan (Khatami AB)': (32.75, 51.86),
        'Tabriz (Sahand AB)': (38.13, 46.24),
        'Shiraz (Vahdati AB)': (29.54, 52.59),
        'Kermanshah': (34.35, 47.16),
    }

    # ── Ground truth (for validation) ──────────────────────────
    true_range = haversine_distance(*TARGET, *LAUNCH_SITE)
    true_bearing = initial_bearing(*TARGET, *LAUNCH_SITE)
    true_terminal = terminal_angle_for_range(true_range)

    print("=" * 60)
    print("GROUND TRUTH (for validation only)")
    print("=" * 60)
    print(f"True bearing from target to launch: {true_bearing:.1f}")
    print(f"True range: {true_range:.0f} km")
    print(f"True terminal angle: {true_terminal:.1f}")
    print()

    # ── Simulate observer measurements ─────────────────────────
    # Two observers at different positions near the target area
    obs1_pos = (31.11, 35.16)  # ~5 km NW of target
    obs2_pos = (31.02, 35.28)  # ~8 km SE of target

    # Compute what each observer would truly see
    true_az1 = initial_bearing(*obs1_pos, *LAUNCH_SITE)
    true_az2 = initial_bearing(*obs2_pos, *LAUNCH_SITE)

    # Add realistic measurement noise (3-degree errors are typical
    # for visual estimation from video footage)
    np.random.seed(42)
    observers = [
        Observer(
            name="Observer 1 (NW)",
            lat=obs1_pos[0], lon=obs1_pos[1],
            azimuth=true_az1 + np.random.normal(0, 2),
            elevation=true_terminal + np.random.normal(0, 2),
            azimuth_error=3.0,
            elevation_error=3.0,
        ),
        Observer(
            name="Observer 2 (SE)",
            lat=obs2_pos[0], lon=obs2_pos[1],
            azimuth=true_az2 + np.random.normal(0, 2),
            elevation=true_terminal + np.random.normal(0, 2),
            azimuth_error=3.0,
            elevation_error=3.0,
        ),
    ]

    # ── Run analysis ───────────────────────────────────────────
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
    os.makedirs(output_dir, exist_ok=True)

    result = analyze_missile_trajectory(
        target=TARGET,
        observers=observers,
        known_sites=KNOWN_SITES,
        trajectory_type='minimum_energy',
        output_file=os.path.join(output_dir, 'dimona_analysis.png'),
        title='Dimona Case Study - Missile Origin Analysis',
    )

    # ── Validation ─────────────────────────────────────────────
    dist_to_truth = haversine_distance(
        result.launch_lat, result.launch_lon, *LAUNCH_SITE)

    print(f"\n{'=' * 60}")
    print("VALIDATION")
    print(f"{'=' * 60}")
    print(f"MLE distance to true launch site: {dist_to_truth:.0f} km")
    print(f"Bearing error: {abs(result.bearing_from_target - true_bearing):.1f}")

    # The key metric: is the correct site ranked #1 by bearing alignment?
    if result.site_assessments:
        top_site = result.site_assessments[0]
        print(f"Top-ranked site: {top_site.name} "
              f"(cross-track: {top_site.cross_track_km:.0f} km)")
        if 'Yazd' in top_site.name:
            print("CORRECT - Yazd Airbase identified as top candidate")
        else:
            print(f"INCORRECT - Expected Yazd, got {top_site.name}")


if __name__ == '__main__':
    main()
