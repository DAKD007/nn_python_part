#!/usr/bin/env python3
"""
Simple helper to read `waypoints.txt` created by `trajectory_gen.py` and
produce two plots (XY top-down and XZ side-view). Saves output to a PNG.

Usage:
    python plot_waypoints.py [path/to/waypoints.txt]

Output:
    - If input is `waypoints.txt`, output image will be `waypoints.png`.
"""
import re
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load_waypoints(path):
    pattern = re.compile(r"\[\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\]")
    xs, ys, zs = [], [], []
    with open(path, "r") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                x = float(m.group(1))
                y = float(m.group(2))
                z = float(m.group(3))
                xs.append(x); ys.append(y); zs.append(z)
    return xs, ys, zs

def plot_and_save(xs, ys, zs, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # XY top-down
    ax = axes[0]
    ax.plot(xs, ys, '-o', markersize=3)
    ax.set_title('XY top-down')
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.grid(True)
    try:
        ax.axis('equal')
    except Exception:
        pass

    # XZ side-view
    ax = axes[1]
    ax.plot(xs, zs, '-o', markersize=3)
    ax.set_title('XZ side-view')
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Z [m]')
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else 'waypoints.txt'
    if not os.path.exists(path):
        print(f"File not found: {path}")
        sys.exit(2)

    xs, ys, zs = load_waypoints(path)
    if not xs:
        print("No waypoints found in file.")
        sys.exit(1)

    out_png = os.path.splitext(path)[0] + '.png'
    plot_and_save(xs, ys, zs, out_png)
    print(f"Saved plot to {out_png} ({len(xs)} points)")

if __name__ == '__main__':
    main()
