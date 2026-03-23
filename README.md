# Geo-Intelligence Trajectory Analysis

**Triangulate missile/projectile launch origins from observer video recordings using OSINT geospatial analysis.**

This tool replicates the methodology pioneered by [Yaniv Erlich](https://x.com/the_yaniv) in his OSINT analysis of Iranian missile trajectories — using multi-observer video geolocation, maximum likelihood estimation, and bearing corridor analysis to identify likely launch origins.

![Example output — Dimona case study](examples/outputs/dimona_analysis.png)

---

## How It Works

### The Problem

After a ballistic missile strike, video recordings from multiple observers near the impact area can be used to reverse-engineer the launch origin. Each video gives partial information:

- **Where** the observer was standing (GPS coordinates)
- **What direction** the missile appeared to come from (compass azimuth)
- **How steep** the missile's descent was (elevation angle)

### The Solution

This tool combines these partial observations using three layers of analysis:

#### 1. Maximum Likelihood Estimation (MLE)

For any candidate launch point, we can predict what each observer *should* have seen (expected azimuth and elevation). The MLE finds the launch point that best matches the actual observations.

The optimization uses **differential evolution** (global search) followed by **Nelder-Mead** (local refinement) to avoid getting stuck in local optima.

#### 2. Ballistic Trajectory Model

A simplified spherical-Earth vacuum model estimates the terminal descent angle as a function of range:

```
terminal_angle = 45 + (angular_range_in_degrees / 4)
```

This comes from the minimum-energy solution for Keplerian ballistic trajectories. For example:
- 1000 km range: ~47.3 degrees terminal angle
- 1500 km range: ~48.4 degrees
- 2000 km range: ~49.3 degrees

Three trajectory types are supported: `minimum_energy` (default), `lofted` (+12 degrees), and `depressed` (-12 degrees).

#### 3. Bearing Corridor Analysis

This is the key insight: **bearing (direction) is strongly constrained, but range is weakly constrained**.

The terminal angle changes by only ~1 degree per 600 km at MRBM ranges. With typical 3-degree measurement errors, range is inherently uncertain by hundreds of kilometers. But the bearing is accurate to ~1-2 degrees.

Instead of relying on the MLE point estimate alone, the tool projects a **bearing corridor** — a wedge extending from the target along the estimated bearing — and ranks known military sites by their **cross-track distance** (perpendicular distance from the bearing line). A site right on the bearing line is a strong candidate regardless of range uncertainty.

### Confidence Intervals

95% confidence regions are computed via the **likelihood-ratio test**:

```
-2 * (LL_max - LL_candidate) < chi2(0.95, df=2)
```

The resulting confidence region is typically elongated along the bearing direction (range uncertainty) but narrow perpendicular to it (bearing is precise).

---

## Quick Start

### Installation

```bash
git clone https://github.com/eyal-weiss/geo-trajectory-analysis.git
cd geo-trajectory-analysis
pip install -r requirements.txt
```

### Run the Example

```bash
python examples/example_dimona.py
```

This runs the Dimona case study and generates an output visualization in `examples/outputs/`.

### Use Your Own Data

```python
from trajectory_analysis import Observer, analyze_missile_trajectory

# Define the target/impact area
target = (31.07, 35.21)  # (lat, lon)

# Define observers (at least 2 recommended)
observers = [
    Observer(
        name="Observer 1",
        lat=31.11, lon=35.16,
        azimuth=83.0,       # compass bearing missile arrives FROM
        elevation=49.0,     # angle above horizon
        azimuth_error=3.0,  # measurement uncertainty (degrees)
        elevation_error=3.0,
    ),
    Observer(
        name="Observer 2",
        lat=31.02, lon=35.28,
        azimuth=83.5,
        elevation=48.0,
        azimuth_error=3.0,
        elevation_error=3.0,
    ),
]

# Known candidate launch sites (optional but recommended)
known_sites = {
    'Site Alpha': (31.90, 54.27),
    'Site Beta': (32.75, 51.86),
}

# Run analysis
result = analyze_missile_trajectory(
    target=target,
    observers=observers,
    known_sites=known_sites,
    output_file='my_analysis.png',
    title='My Analysis',
)

# Access results
print(f"Bearing: {result.bearing_from_target:.1f} +/-{result.bearing_uncertainty_deg:.1f}")
print(f"Top candidate: {result.site_assessments[0].name}")
```

See [`examples/example_template.py`](examples/example_template.py) for a fill-in-the-blanks template.

---

## Input Reference

### Observer

| Parameter | Type | Description |
|-----------|------|-------------|
| `name` | str | Human-readable label |
| `lat` | float | Latitude in degrees N |
| `lon` | float | Longitude in degrees E |
| `azimuth` | float | Compass bearing the missile arrives FROM (0=N, 90=E, 180=S, 270=W) |
| `elevation` | float | Angle of missile trail above the horizon (degrees) |
| `azimuth_error` | float | 1-sigma measurement error on azimuth (default: 3.0) |
| `elevation_error` | float | 1-sigma measurement error on elevation (default: 3.0) |

### Trajectory Types

| Type | Description | Terminal angle adjustment |
|------|-------------|-------------------------|
| `minimum_energy` | Standard ballistic trajectory (default) | None |
| `lofted` | High/lofted trajectory | +12 degrees steeper |
| `depressed` | Low/depressed trajectory | -12 degrees shallower |

---

## Output Reference

### AnalysisResult

| Field | Description |
|-------|-------------|
| `launch_lat`, `launch_lon` | MLE launch point coordinates |
| `range_km` | Distance from target to MLE launch point |
| `bearing_from_target` | Compass bearing from target toward launch |
| `bearing_uncertainty_deg` | 95% CI half-width on bearing |
| `terminal_angle` | Estimated terminal descent angle |
| `confidence_region` | List of (lat, lon) points forming the 95% CI boundary |
| `site_assessments` | List of SiteAssessment objects, ranked by bearing alignment |

### SiteAssessment

| Field | Description |
|-------|-------------|
| `cross_track_km` | Perpendicular distance from the bearing line (lower = better) |
| `along_track_km` | Distance along the bearing line from target |
| `bearing_offset_deg` | Angular offset from the MLE bearing |

### Visualization

The output is a two-panel PNG:

- **Left panel**: Map showing the bearing corridor (orange wedge), 95% confidence region (red), MLE bearing line, observer lines, and known sites color-coded by alignment
- **Right panel**: Bar chart ranking known sites by cross-track distance

---

## Validation

Tested across 20 random noise seeds on the Dimona case study (synthetic data with ground truth):

| Metric | Result |
|--------|--------|
| Correct site ranked #1 | 90% (18/20) |
| Mean bearing error | +0.3 degrees |
| Bearing std deviation | 1.4 degrees |

In the 2/20 cases where the correct site wasn't ranked #1, the second-ranked site (Isfahan, in a similar direction) was selected — still pointing to the correct region.

---

## Video Angle Conversion

If observers measured the missile trail angle from video frames rather than compass bearings, use the built-in converter:

```python
from trajectory_analysis import video_angle_to_bearing

azimuth, elevation = video_angle_to_bearing(
    video_angle_ccw=131,    # angle in video, CCW from right horizontal
    camera_heading=350,      # compass direction camera faces
    camera_tilt=0,           # camera tilt above horizontal
)
```

**Note**: This is an approximation. Precise conversion requires full camera calibration (intrinsic matrix, lens distortion, FOV).

---

## Limitations

- **Observers must be near the target** (~50 km) — the model assumes observers see the terminal phase of the trajectory
- **Ballistic trajectories only** — not applicable to cruise missiles, drones, or guided munitions with non-ballistic flight paths
- **Range is inherently uncertain** — terminal descent angle is a weak function of range for medium/long-range missiles; the bearing corridor approach mitigates this but cannot eliminate it
- **Simplified ballistic model** — vacuum, spherical Earth, no drag; real terminal angles are affected by atmospheric reentry and trajectory shaping
- **Video-to-bearing conversion is approximate** without full camera calibration
- **More observers = better results** — 2 is the minimum; 3+ significantly improve both bearing and range estimates

---

## Credits

- Methodology inspired by [Yaniv Erlich](https://x.com/the_yaniv)'s OSINT analysis of ballistic missile trajectories
- Built with NumPy, SciPy, and Matplotlib

## License

MIT
