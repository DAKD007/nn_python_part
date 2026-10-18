#!/usr/bin/env python3
"""
Direction / chirality bias check for waypoint trajectories.

All metrics are normalised to [-1, 1] (0 = unbiased):
  heading R1    : length of the mean unit heading vector (prefers one direction, e.g. +x / -y)
  heading R2    : same on doubled angles (prefers one axis, e.g. mostly along x)
  turn balance  : (sum of signed turn angles) / (sum of |turn angles|), + = left (CCW)
  altitude bal. : (#above z_ref - #below z_ref) / (#above + #below) waypoints
                  (only scored with include_z=True)
  climb balance : (#climbing - #descending) / (#climbing + #descending) segments
                  (reported only, shows climb/descent rate asymmetry)
  centroid off. : max(|cx - x_mid| / x_half, |cy - y_mid| / y_half), in [0, 1]
                  (scored as centroid_weight * offset; 0 = not scored)

Headings are weighted per waypoint segment, not per metre: weighting by length would
telescope to (end - start) / path length, which is always ~0 inside a bounded box.

Usage:  python bias_check.py [--z-ref Z] [--xy-bounds XMIN XMAX YMIN YMAX]
                             [--centroid-weight W] waypoints.txt [more.txt ...]
        (defaults: z_ref and xy bounds from each file's own range)
"""
import argparse
import math
import re

WAYPOINT_RE = re.compile(r"\[\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\]")
OCTANTS = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]


def load_waypoints(path):
    with open(path) as f:
        return [tuple(float(v) for v in m.groups()) for m in map(WAYPOINT_RE.search, f) if m]


def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def resultant(angles, k=1):
    """Mean resultant of k*angle: (length, mean direction of the original angle)."""
    c = sum(math.cos(k * a) for a in angles) / len(angles)
    s = sum(math.sin(k * a) for a in angles) / len(angles)
    return math.hypot(c, s), math.atan2(s, c) / k


def analyze(waypoints, include_z=False, z_ref=None, xy_bounds=None, centroid_weight=0.0,
            min_step=1e-3, min_turn_deg=5.0):
    """include_z: count altitude balance around z_ref in the score.
    z_ref: reference altitude; None = middle of the trajectory's own z range.
    xy_bounds: (x_min, x_max, y_min, y_max) the centroid offset is measured in;
    None = the trajectory's own xy range.
    centroid_weight: weight of the centroid offset in the score (0 = not scored)."""
    headings, climbs, descents = [], [], []
    for a, b in zip(waypoints, waypoints[1:]):
        dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        if math.hypot(dx, dy) > min_step:
            headings.append(math.atan2(dy, dx))
        if dz > min_step:
            climbs.append(dz)
        elif dz < -min_step:
            descents.append(-dz)

    turns = [wrap_angle(h2 - h1) for h1, h2 in zip(headings, headings[1:])]
    abs_turn = sum(abs(t) for t in turns)
    thr = math.radians(min_turn_deg)

    r1, _ = resultant(headings, 1)
    r2, axis = resultant(headings, 2)
    octants = [0] * 8
    for h in headings:
        octants[round(h / (math.pi / 4)) % 8] += 1

    n_vert = len(climbs) + len(descents)
    zs = [p[2] for p in waypoints]
    if z_ref is None:
        z_ref = (min(zs) + max(zs)) / 2
    n_above = sum(z > z_ref for z in zs)
    n_below = sum(z < z_ref for z in zs)

    centroid = tuple(sum(p[i] for p in waypoints) / len(waypoints) for i in range(3))
    if xy_bounds is None:
        xy_bounds = (min(p[0] for p in waypoints), max(p[0] for p in waypoints),
                     min(p[1] for p in waypoints), max(p[1] for p in waypoints))
    x_lo, x_hi, y_lo, y_hi = xy_bounds
    centroid_offset = max(abs(centroid[0] - (x_lo + x_hi) / 2) / ((x_hi - x_lo) / 2),
                          abs(centroid[1] - (y_lo + y_hi) / 2) / ((y_hi - y_lo) / 2))

    stats = {
        "n_waypoints": len(waypoints),
        "heading_mean": (sum(math.cos(h) for h in headings) / len(headings),
                         sum(math.sin(h) for h in headings) / len(headings)),
        "heading_r1": r1,
        "heading_r2": r2,
        "heading_axis_deg": math.degrees(axis) % 180,
        "octants": [n / len(headings) for n in octants],
        "turn_balance": sum(turns) / abs_turn if abs_turn else 0.0,
        "turns_left": sum(t > thr for t in turns),
        "turns_right": sum(t < -thr for t in turns),
        "climb_balance": (len(climbs) - len(descents)) / n_vert if n_vert else 0.0,
        "n_climb": len(climbs),
        "n_descent": len(descents),
        "mean_climb": sum(climbs) / len(climbs) if climbs else 0.0,
        "mean_descent": sum(descents) / len(descents) if descents else 0.0,
        "net_dz": waypoints[-1][2] - waypoints[0][2],
        "z_ref": z_ref,
        "altitude_balance": (n_above - n_below) / (n_above + n_below) if n_above + n_below else 0.0,
        "n_above": n_above,
        "n_below": n_below,
        "centroid": centroid,
        "centroid_offset": centroid_offset,
        "centroid_weight": centroid_weight,
        "include_z": include_z,
    }
    scored = [r1, r2, abs(stats["turn_balance"])]
    if include_z:
        scored.append(abs(stats["altitude_balance"]))
    if centroid_weight:
        scored.append(centroid_weight * centroid_offset)
    stats["score"] = max(scored)
    return stats


def print_report(s, title="Bias report"):
    mx, my = s["heading_mean"]
    cx, cy, cz = s["centroid"]
    print(f"{title} ({s['n_waypoints']} waypoints)")
    print(f"  heading mean vector (x, y) : {mx:+.3f}, {my:+.3f}   R1 = {s['heading_r1']:.3f}")
    print(f"  heading axis preference    : R2 = {s['heading_r2']:.3f} (along {s['heading_axis_deg']:.0f} deg)")
    print("  heading histogram          : " + "  ".join(
        f"{name} {frac:.0%}" for name, frac in zip(OCTANTS, s["octants"])))
    print(f"  turn balance (+ = left)    : {s['turn_balance']:+.3f}   "
          f"(left {s['turns_left']} / right {s['turns_right']} vertices)")
    print(f"  climb balance (+ = up)     : {s['climb_balance']:+.3f}   "
          f"(up {s['n_climb']} / down {s['n_descent']} segments, "
          f"mean |dz| {s['mean_climb']:.2f} / {s['mean_descent']:.2f} m, net {s['net_dz']:+.1f} m)"
          "  [not scored]")
    print(f"  altitude balance (+ = high): {s['altitude_balance']:+.3f}   "
          f"(above {s['n_above']} / below {s['n_below']} waypoints, z_ref {s['z_ref']:.1f} m)"
          + ("" if s["include_z"] else "  [not scored]"))
    print(f"  centroid (x, y, z)         : {cx:+.1f}, {cy:+.1f}, {cz:.1f} m   "
          f"offset {s['centroid_offset']:.3f} of half box"
          + (f" (x{s['centroid_weight']} in score)" if s["centroid_weight"] else "  [not scored]"))
    print(f"  bias score (max of scored) : {s['score']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--z-ref", type=float, default=None,
                        help="reference altitude for the altitude balance (default: middle of z range)")
    parser.add_argument("--xy-bounds", type=float, nargs=4, default=None, metavar=("XMIN", "XMAX", "YMIN", "YMAX"),
                        help="box the centroid offset is measured in (default: the file's own xy range)")
    parser.add_argument("--centroid-weight", type=float, default=0.25,
                        help="weight of the centroid offset in the score (default: 0.25, 0 = not scored)")
    args = parser.parse_args()
    for path in args.files:
        print_report(analyze(load_waypoints(path), include_z=True, z_ref=args.z_ref,
                             xy_bounds=args.xy_bounds, centroid_weight=args.centroid_weight), title=path)
        print()
