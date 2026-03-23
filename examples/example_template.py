#!/usr/bin/env python3
"""
Template for running your own trajectory analysis.

Fill in the sections below with your data and run:
    python examples/example_template.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trajectory_analysis import Observer, analyze_missile_trajectory


def main():
    # ── 1. Define the target / impact area ─────────────────────
    target = (
        0.0,    # latitude (degrees N, negative for S)
        0.0,    # longitude (degrees E, negative for W)
    )

    # ── 2. Define observers ────────────────────────────────────
    # Each observer needs:
    #   - GPS position (lat, lon)
    #   - azimuth: compass bearing the missile arrives FROM
    #     (0=N, 90=E, 180=S, 270=W)
    #   - elevation: angle of missile trail above the horizon
    #   - error estimates (default: 3 degrees each)
    observers = [
        Observer(
            name="Observer 1",
            lat=0.0, lon=0.0,
            azimuth=0.0,       # bearing missile comes FROM
            elevation=45.0,    # angle above horizon
            azimuth_error=3.0,
            elevation_error=3.0,
        ),
        Observer(
            name="Observer 2",
            lat=0.0, lon=0.0,
            azimuth=0.0,
            elevation=45.0,
            azimuth_error=3.0,
            elevation_error=3.0,
        ),
        # Add more observers for better accuracy
    ]

    # ── 3. Define candidate launch sites (optional) ────────────
    # If you have a list of known military bases / launch pads,
    # the tool will rank them by alignment with the bearing corridor.
    known_sites = {
        'Site A': (0.0, 0.0),
        'Site B': (0.0, 0.0),
        # ... add more
    }

    # ── 4. Choose trajectory model ─────────────────────────────
    # 'minimum_energy' - standard ballistic (default, best for most cases)
    # 'lofted'         - high trajectory (steeper terminal angle)
    # 'depressed'      - low trajectory (shallower terminal angle)
    trajectory_type = 'minimum_energy'

    # ── 5. Run ─────────────────────────────────────────────────
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
    os.makedirs(output_dir, exist_ok=True)

    result = analyze_missile_trajectory(
        target=target,
        observers=observers,
        known_sites=known_sites,
        trajectory_type=trajectory_type,
        output_file=os.path.join(output_dir, 'my_analysis.png'),
        title='My Trajectory Analysis',
    )

    # ── 6. Access results programmatically ─────────────────────
    print(f"\nLaunch point: {result.launch_lat:.4f}N, {result.launch_lon:.4f}E")
    print(f"Bearing: {result.bearing_from_target:.1f} "
          f"(+/-{result.bearing_uncertainty_deg:.1f})")
    print(f"Range: {result.range_km:.0f} km")

    if result.site_assessments:
        print(f"\nTop candidate: {result.site_assessments[0].name} "
              f"({result.site_assessments[0].cross_track_km:.0f} km from bearing line)")


if __name__ == '__main__':
    main()
