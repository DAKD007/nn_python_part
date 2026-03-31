#!/usr/bin/env python3
"""
Simple helper to read waypoints created by `trajectory_gen(_upd).py` and
produce two plots (XY top-down and XZ side-view). Saves output to an SVG.
"""
import re
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -----------------------------
# CONFIGURATION
# -----------------------------
CONFIG = {
    "input_file": "shifted_waypoints_comp_1.txt",
    "line_color": "red"  # You can use standard color names or hex codes (e.g., "#FF5733")
}

# -----------------------------
# PLOTTING LOGIC
# -----------------------------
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

def plot_and_save(xs, ys, zs, out_path, config):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    color = config["line_color"]

    # XY top-down
    ax = axes[0]
    ax.plot(xs, ys, '-o', markersize=3, color=color)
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
    ax.plot(xs, zs, '-o', markersize=3, color=color)
    ax.set_title('XZ side-view')
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Z [m]')
    ax.grid(True)

    plt.tight_layout()
    # Save explicitly as SVG
    plt.savefig(out_path, format="svg")
    plt.close(fig)

def main(config):
    path = config["input_file"]
    
    if not os.path.exists(path):
        print(f"File not found: {path}")
        sys.exit(2)

    xs, ys, zs = load_waypoints(path)
    if not xs:
        print("No waypoints found in file.")
        sys.exit(1)

    # Generate the output filename by replacing the .txt extension with .svg
    out_svg = os.path.splitext(path)[0] + '.svg'
    
    plot_and_save(xs, ys, zs, out_svg, config)
    print(f"Saved plot to {out_svg} ({len(xs)} points)")

# -----------------------------
# RUN
# -----------------------------
if __name__ == '__main__':
    main(CONFIG)