#!/usr/bin/env python3
"""
Geo-Intelligence Trajectory Analysis Tool

Triangulates missile/projectile launch origins from multiple observer
video recordings using ballistic trajectory modeling and maximum
likelihood estimation.

Methodology inspired by Yaniv Erlich's OSINT analysis of missile
trajectories using multi-observer video geolocation.

Usage:
    from trajectory_analysis import Observer, analyze_missile_trajectory

    result = analyze_missile_trajectory(
        target=(lat, lon),
        observers=[Observer("name", lat, lon, azimuth, elevation), ...],
        known_sites={"Site Name": (lat, lon), ...},
        output_file="analysis.png"
    )
"""

import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.stats import chi2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dataclasses import dataclass, field

# ============================================================
# Constants
# ============================================================
EARTH_RADIUS_KM = 6371.0

# ============================================================
# Data classes
# ============================================================
@dataclass
class Observer:
    """An observer who recorded a missile/projectile.

    Args:
        name:            Human-readable label for this observer
        lat:             Latitude in degrees North
        lon:             Longitude in degrees East
        azimuth:         Compass bearing FROM which the missile arrives
                         (0=N, 90=E, 180=S, 270=W)
        elevation:       Elevation angle of missile trail above horizon (degrees)
        azimuth_error:   1-sigma measurement uncertainty on azimuth (degrees)
        elevation_error: 1-sigma measurement uncertainty on elevation (degrees)
    """
    name: str
    lat: float
    lon: float
    azimuth: float
    elevation: float
    azimuth_error: float = 3.0
    elevation_error: float = 3.0


@dataclass
class SiteAssessment:
    """Assessment of a known site relative to the bearing corridor."""
    name: str
    lat: float
    lon: float
    range_from_target_km: float
    bearing_from_target: float
    cross_track_km: float
    along_track_km: float
    bearing_offset_deg: float
    likelihood_rank: float


@dataclass
class AnalysisResult:
    """Result of trajectory analysis."""
    launch_lat: float
    launch_lon: float
    confidence_region: list
    range_km: float
    bearing_from_target: float
    bearing_uncertainty_deg: float
    terminal_angle: float
    log_likelihood: float
    distances_to_sites: dict = field(default_factory=dict)
    site_assessments: list = field(default_factory=list)


# ============================================================
# Geodesic utilities
# ============================================================
def haversine_distance(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between two points on Earth."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    return EARTH_RADIUS_KM * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def initial_bearing(lat1, lon1, lat2, lon2):
    """Compass bearing from point 1 to point 2 (degrees, 0=N, 90=E)."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def destination_point(lat, lon, bearing_deg, distance_km):
    """Find the point at a given distance and bearing from a start point."""
    lat1 = np.radians(lat)
    lon1 = np.radians(lon)
    brng = np.radians(bearing_deg)
    d = distance_km / EARTH_RADIUS_KM
    lat2 = np.arcsin(np.sin(lat1) * np.cos(d) +
                     np.cos(lat1) * np.sin(d) * np.cos(brng))
    lon2 = lon1 + np.arctan2(np.sin(brng) * np.sin(d) * np.cos(lat1),
                              np.cos(d) - np.sin(lat1) * np.sin(lat2))
    return np.degrees(lat2), ((np.degrees(lon2) + 540) % 360) - 180


# ============================================================
# Ballistic model
# ============================================================
def terminal_angle_for_range(range_km, trajectory_type='minimum_energy'):
    """
    Estimate terminal descent angle (degrees above horizon) for a
    ballistic trajectory of a given ground-track range.

    Uses a spherical-Earth, vacuum approximation:
        terminal angle = 45 + (angular_range_in_degrees / 4)

    The 'lofted' and 'depressed' options apply offsets to bracket
    real-world uncertainty from atmospheric drag and trajectory shaping.

    Args:
        range_km:        Ground-track distance from launch to target (km)
        trajectory_type: 'minimum_energy' | 'lofted' | 'depressed'

    Returns:
        Terminal descent angle in degrees above the horizon
    """
    theta_deg = np.degrees(range_km / EARTH_RADIUS_KM)
    base_angle = 45.0 + theta_deg / 4.0

    adjustments = {
        'minimum_energy': 0,
        'lofted': 12,
        'depressed': -12,
    }
    return base_angle + adjustments.get(trajectory_type, 0)


# ============================================================
# Likelihood model
# ============================================================
def angle_diff(a, b):
    """Signed angular difference in [-180, 180]."""
    return (a - b + 180) % 360 - 180


def log_likelihood(launch_lat, launch_lon, target_lat, target_lon,
                   observers, trajectory_type='minimum_energy'):
    """
    Log-likelihood of a candidate launch point given observer measurements.

    For each observer, computes the expected azimuth (bearing from observer
    to launch point) and expected elevation (terminal descent angle for
    the launch-to-target range), then scores how well these match the
    observer's actual measurements under Gaussian error.
    """
    range_km = haversine_distance(launch_lat, launch_lon, target_lat, target_lon)
    if range_km < 50:
        return -1e10

    expected_terminal = terminal_angle_for_range(range_km, trajectory_type)

    ll = 0.0
    for obs in observers:
        expected_az = initial_bearing(obs.lat, obs.lon, launch_lat, launch_lon)
        az_err = angle_diff(obs.azimuth, expected_az)
        el_err = obs.elevation - expected_terminal
        ll -= 0.5 * (az_err / obs.azimuth_error) ** 2
        ll -= 0.5 * (el_err / obs.elevation_error) ** 2
    return ll


def _neg_ll(params, target_lat, target_lon, observers, trajectory_type):
    return -log_likelihood(params[0], params[1],
                           target_lat, target_lon, observers, trajectory_type)


# ============================================================
# Core analysis
# ============================================================
def find_launch_point(target_lat, target_lon, observers,
                      trajectory_type='minimum_energy',
                      search_radius_km=3000):
    """
    Find the maximum-likelihood launch point.

    Uses differential evolution for global search followed by
    Nelder-Mead for local refinement.
    """
    dlat = search_radius_km / 111.0
    dlon = search_radius_km / (111.0 * max(np.cos(np.radians(target_lat)), 0.1))
    bounds = [(target_lat - dlat, target_lat + dlat),
              (target_lon - dlon, target_lon + dlon)]

    res_global = differential_evolution(
        _neg_ll, bounds=bounds,
        args=(target_lat, target_lon, observers, trajectory_type),
        seed=42, maxiter=1000, tol=1e-10, polish=False
    )

    res = minimize(_neg_ll, res_global.x,
                   args=(target_lat, target_lon, observers, trajectory_type),
                   method='Nelder-Mead',
                   options={'xatol': 1e-7, 'fatol': 1e-12, 'maxiter': 10000})

    launch_lat, launch_lon = res.x
    rng = haversine_distance(launch_lat, launch_lon, target_lat, target_lon)
    bearing = initial_bearing(target_lat, target_lon, launch_lat, launch_lon)
    terminal = terminal_angle_for_range(rng, trajectory_type)

    ci = compute_confidence_region(
        launch_lat, launch_lon, target_lat, target_lon,
        observers, trajectory_type, -res.fun)

    bearing_unc = compute_bearing_uncertainty(
        target_lat, target_lon, observers, trajectory_type,
        bearing, -res.fun)

    return AnalysisResult(
        launch_lat=launch_lat, launch_lon=launch_lon,
        confidence_region=ci, range_km=rng,
        bearing_from_target=bearing,
        bearing_uncertainty_deg=bearing_unc,
        terminal_angle=terminal,
        log_likelihood=-res.fun)


def compute_confidence_region(mle_lat, mle_lon, target_lat, target_lon,
                               observers, trajectory_type, max_ll,
                               n_rays=72, max_search_km=800):
    """
    Compute the 95% confidence region boundary via likelihood-ratio test.

    For each of n_rays radial directions from the MLE point, binary-searches
    outward until the log-likelihood drops below the chi-squared threshold.
    """
    threshold = max_ll - chi2.ppf(0.95, df=2) / 2
    boundary = []
    for angle_deg in np.linspace(0, 360, n_rays, endpoint=False):
        lo, hi = 0.0, max_search_km
        for _ in range(40):
            mid = (lo + hi) / 2
            pt = destination_point(mle_lat, mle_lon, angle_deg, mid)
            ll = log_likelihood(pt[0], pt[1], target_lat, target_lon,
                                observers, trajectory_type)
            if ll > threshold:
                lo = mid
            else:
                hi = mid
        bnd = destination_point(mle_lat, mle_lon, angle_deg, (lo + hi) / 2)
        boundary.append(bnd)
    boundary.append(boundary[0])
    return boundary


# ============================================================
# Bearing corridor analysis
# ============================================================
def compute_bearing_uncertainty(target_lat, target_lon, observers,
                                 trajectory_type, mle_bearing, max_ll):
    """
    Compute the 95% confidence interval half-width on the bearing
    by profiling the likelihood along offset bearings.
    """
    threshold = max_ll - chi2.ppf(0.95, df=1) / 2

    half_width = 0.0
    for delta in np.arange(0.1, 30, 0.1):
        for sign in [+1, -1]:
            test_bearing = (mle_bearing + sign * delta) % 360
            best_ll = -1e10
            for r in np.linspace(500, 4000, 50):
                pt = destination_point(target_lat, target_lon, test_bearing, r)
                ll = log_likelihood(pt[0], pt[1], target_lat, target_lon,
                                    observers, trajectory_type)
                best_ll = max(best_ll, ll)
            if best_ll < threshold:
                half_width = max(half_width, delta - 0.05)
                break
        else:
            continue
        break

    if half_width == 0:
        half_width = delta
    return half_width


def assess_known_sites(target_lat, target_lon, mle_bearing, observers,
                        trajectory_type, known_sites):
    """
    For each known site, compute how well it aligns with the bearing
    corridor (cross-track distance) and its likelihood.

    Sites are ranked by cross-track distance (lower = better alignment
    with the estimated bearing line).
    """
    assessments = []
    for name, (lat, lon) in known_sites.items():
        rng = haversine_distance(target_lat, target_lon, lat, lon)
        brg = initial_bearing(target_lat, target_lon, lat, lon)
        offset = angle_diff(brg, mle_bearing)

        cross_track = rng * np.sin(np.radians(offset))
        along_track = rng * np.cos(np.radians(offset))

        ll = log_likelihood(lat, lon, target_lat, target_lon,
                            observers, trajectory_type)

        assessments.append(SiteAssessment(
            name=name, lat=lat, lon=lon,
            range_from_target_km=rng,
            bearing_from_target=brg,
            cross_track_km=abs(cross_track),
            along_track_km=along_track,
            bearing_offset_deg=offset,
            likelihood_rank=ll))

    assessments.sort(key=lambda s: s.cross_track_km)
    return assessments


# ============================================================
# Video-angle to compass-bearing converter
# ============================================================
def video_angle_to_bearing(video_angle_ccw, camera_heading, camera_tilt=0):
    """
    Convert a missile trail angle measured in a video frame to an
    approximate compass azimuth and elevation.

    This is a simplified conversion that assumes a level camera with
    a wide field of view. For precise results, a full camera calibration
    (intrinsic matrix, lens distortion, FOV) would be needed.

    Args:
        video_angle_ccw: Angle of missile trail in video, measured
                         counter-clockwise from right-horizontal (degrees)
        camera_heading:  Compass direction the camera faces (degrees, 0=N)
        camera_tilt:     Camera tilt above horizontal (degrees, 0=level)

    Returns:
        (azimuth, elevation) tuple in degrees
    """
    horiz_offset = 90.0 - video_angle_ccw
    azimuth = (camera_heading + horiz_offset + 360) % 360

    elevation = abs(video_angle_ccw - 90) if video_angle_ccw > 90 else (90 - video_angle_ccw)
    elevation += camera_tilt

    return azimuth, elevation


# ============================================================
# Visualization
# ============================================================
def plot_analysis(target, observers, result, known_sites=None,
                  title="Missile Trajectory Analysis",
                  output_file="trajectory_analysis.png"):
    """
    Generate a two-panel visualization of the analysis.

    Left panel:  Map view with bearing corridor, 95% CI, ground track,
                 observer lines, target, MLE point, and known sites.
    Right panel: Bar chart ranking known sites by cross-track distance
                 (proximity to the bearing line).
    """
    target_lat, target_lon = target
    fig, axes = plt.subplots(1, 2, figsize=(20, 10),
                              gridspec_kw={'width_ratios': [3, 1]})
    ax = axes[0]

    pts_lat = [target_lat, result.launch_lat] + [o.lat for o in observers]
    pts_lon = [target_lon, result.launch_lon] + [o.lon for o in observers]
    if result.confidence_region:
        pts_lat += [p[0] for p in result.confidence_region]
        pts_lon += [p[1] for p in result.confidence_region]
    if known_sites:
        pts_lat += [v[0] for v in known_sites.values()]
        pts_lon += [v[1] for v in known_sites.values()]

    margin = 2
    ax.set_xlim(min(pts_lon) - margin, max(pts_lon) + margin)
    ax.set_ylim(min(pts_lat) - margin, max(pts_lat) + margin)

    # Bearing corridor (shaded wedge)
    bearing_unc = result.bearing_uncertainty_deg
    max_range = max(result.range_km * 1.3, 3000)
    corridor_left = [destination_point(target_lat, target_lon,
                     result.bearing_from_target - bearing_unc, d)
                     for d in np.linspace(0, max_range, 60)]
    corridor_right = [destination_point(target_lat, target_lon,
                      result.bearing_from_target + bearing_unc, d)
                      for d in np.linspace(0, max_range, 60)]
    corridor_lons = ([target_lon] +
                     [p[1] for p in corridor_left] +
                     [p[1] for p in reversed(corridor_right)])
    corridor_lats = ([target_lat] +
                     [p[0] for p in corridor_left] +
                     [p[0] for p in reversed(corridor_right)])
    ax.fill(corridor_lons, corridor_lats, alpha=0.08, color='orange',
            label=f'Bearing corridor ({bearing_unc:.1f})')

    # 95% confidence region
    if result.confidence_region:
        ci_lons = [p[1] for p in result.confidence_region]
        ci_lats = [p[0] for p in result.confidence_region]
        ax.fill(ci_lons, ci_lats, alpha=0.15, color='red',
                label='95% Confidence Region')
        ax.plot(ci_lons, ci_lats, 'r--', alpha=0.5, lw=1)

    # MLE bearing line
    track_pts = [destination_point(target_lat, target_lon,
                                   result.bearing_from_target,
                                   i * max_range / 100)
                 for i in range(101)]
    ax.plot([p[1] for p in track_pts], [p[0] for p in track_pts],
            'r-', lw=2.5, alpha=0.8, label='MLE bearing line')

    # Observer bearing lines
    for i, obs in enumerate(observers):
        line_pts = [destination_point(obs.lat, obs.lon, obs.azimuth, d)
                    for d in range(0, int(max_range), 20)]
        ax.plot([p[1] for p in line_pts], [p[0] for p in line_pts],
                '--', alpha=0.35, lw=1, color='blue',
                label='Observer bearings' if i == 0 else None)

    # Target
    ax.plot(target_lon, target_lat, 'r*', ms=20, zorder=5, label='Target area')
    ax.annotate('TARGET', (target_lon, target_lat),
                textcoords="offset points", xytext=(10, -15),
                fontsize=9, fontweight='bold', color='red')

    # Observers
    for obs in observers:
        ax.plot(obs.lon, obs.lat, 'bs', ms=8, zorder=5)
        ax.annotate(obs.name, (obs.lon, obs.lat),
                    textcoords="offset points", xytext=(8, 5),
                    fontsize=7, color='blue')

    # MLE launch point
    ax.plot(result.launch_lon, result.launch_lat, 'g^', ms=15, zorder=5,
            label=f'MLE Launch ({result.launch_lat:.2f}N, {result.launch_lon:.2f}E)')

    # Known sites
    if known_sites and result.site_assessments:
        for sa in result.site_assessments:
            in_corridor = sa.cross_track_km < 100
            marker = 'D' if in_corridor else 'o'
            color = 'darkgreen' if in_corridor else 'dimgray'
            ms = 10 if in_corridor else 7
            ax.plot(sa.lon, sa.lat, marker, color=color, ms=ms, zorder=5)
            ax.annotate(f'{sa.name}\n(xtrk:{sa.cross_track_km:.0f}km)',
                        (sa.lon, sa.lat),
                        textcoords="offset points", xytext=(8, 5),
                        fontsize=7, fontweight='bold', color=color)

    ax.set_xlabel('Longitude', fontsize=12)
    ax.set_ylabel('Latitude', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_aspect(1 / np.cos(np.radians(np.mean(pts_lat))))

    info = (f"Bearing: {result.bearing_from_target:.1f} "
            f"({result.bearing_uncertainty_deg:.1f})\n"
            f"MLE Range: {result.range_km:.0f} km\n"
            f"Terminal angle: {result.terminal_angle:.1f}\n"
            f"MLE: {result.launch_lat:.2f}N, {result.launch_lon:.2f}E")
    ax.text(0.98, 0.02, info, transform=ax.transAxes, fontsize=9,
            va='bottom', ha='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    # Right panel: site ranking
    ax2 = axes[1]
    if result.site_assessments:
        names = [sa.name for sa in result.site_assessments]
        cross_tracks = [sa.cross_track_km for sa in result.site_assessments]
        colors = ['darkgreen' if ct < 100 else 'dimgray' for ct in cross_tracks]
        ax2.barh(range(len(names)), cross_tracks, color=colors, alpha=0.7)
        ax2.set_yticks(range(len(names)))
        ax2.set_yticklabels(names, fontsize=8)
        ax2.set_xlabel('Cross-track distance (km)', fontsize=10)
        ax2.set_title('Site Alignment\n(lower = better match)', fontsize=11)
        ax2.axvline(x=100, color='orange', ls='--', alpha=0.5, label='100 km threshold')
        ax2.legend(fontsize=8)
        ax2.invert_yaxis()
        for i, ct in enumerate(cross_tracks):
            ax2.text(ct + 5, i, f'{ct:.0f} km', va='center', fontsize=8)
    else:
        ax2.text(0.5, 0.5, 'No known sites\nprovided', transform=ax2.transAxes,
                 ha='center', va='center', fontsize=12)

    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_file}")


# ============================================================
# High-level API
# ============================================================
def analyze_missile_trajectory(target, observers, known_sites=None,
                                trajectory_type='minimum_energy',
                                output_file='trajectory_analysis.png',
                                title='Missile Trajectory Analysis'):
    """
    Run the full trajectory analysis pipeline.

    Args:
        target:          (lat, lon) of the impact/target area
        observers:       List of Observer objects (at least 2 recommended)
        known_sites:     Dict of {"Site Name": (lat, lon)} for candidate
                         launch locations to evaluate
        trajectory_type: 'minimum_energy' (default), 'lofted', or 'depressed'
        output_file:     Path for the output visualization PNG
        title:           Plot title

    Returns:
        AnalysisResult with MLE launch point, confidence region,
        bearing corridor analysis, and site assessments
    """
    target_lat, target_lon = target

    print("=" * 60)
    print("MISSILE TRAJECTORY ANALYSIS")
    print("=" * 60)
    print(f"Target: {target_lat:.4f}N, {target_lon:.4f}E")
    print(f"Observers: {len(observers)}")
    for obs in observers:
        print(f"  {obs.name}: ({obs.lat:.4f}N, {obs.lon:.4f}E) "
              f"az={obs.azimuth:.1f} el={obs.elevation:.1f}")
    print(f"Trajectory model: {trajectory_type}\n")

    print("Running maximum likelihood estimation...")
    result = find_launch_point(target_lat, target_lon, observers,
                               trajectory_type)

    if known_sites:
        for name, (lat, lon) in known_sites.items():
            result.distances_to_sites[name] = haversine_distance(
                result.launch_lat, result.launch_lon, lat, lon)

        result.site_assessments = assess_known_sites(
            target_lat, target_lon, result.bearing_from_target,
            observers, trajectory_type, known_sites)

    print(f"\n{'=' * 60}")
    print("RESULTS")
    print(f"{'=' * 60}")
    print(f"Launch point (MLE):  {result.launch_lat:.4f}N, {result.launch_lon:.4f}E")
    print(f"Range to target:     {result.range_km:.0f} km")
    print(f"Bearing from target: {result.bearing_from_target:.1f} "
          f"(+/-{result.bearing_uncertainty_deg:.1f} at 95%)")
    print(f"Terminal angle:      {result.terminal_angle:.1f}")
    print(f"\nNOTE: Bearing (direction) is well-constrained. "
          f"Range is weakly constrained by")
    print(f"      elevation alone. Use bearing corridor to identify candidates.")

    if result.site_assessments:
        print(f"\n{'=' * 60}")
        print("BEARING CORRIDOR ANALYSIS (ranked by alignment)")
        print(f"{'=' * 60}")
        print(f"{'Site':<25} {'Range':>7} {'Bearing':>8} {'Off-axis':>9} "
              f"{'Cross-trk':>10} {'Along-trk':>10}")
        print("-" * 75)
        for sa in result.site_assessments:
            on_line = "*" if sa.cross_track_km < 50 else ""
            print(f"{sa.name:<25} {sa.range_from_target_km:>6.0f}km "
                  f"{sa.bearing_from_target:>7.1f} "
                  f"{sa.bearing_offset_deg:>+8.1f} "
                  f"{sa.cross_track_km:>9.0f}km "
                  f"{sa.along_track_km:>9.0f}km {on_line}")
        print(f"\n* = within 50 km of bearing line (strong candidate)")

    print(f"\nGenerating visualization...")
    plot_analysis(target, observers, result, known_sites, title, output_file)
    return result
