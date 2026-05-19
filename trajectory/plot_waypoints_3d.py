#!/usr/bin/env python3
"""
Simple helper to read waypoints created by `trajectory_gen_xxx.py` and
produce an interactive 3D plot using Plotly. Saves output to an HTML file.
"""
import re
import os
import sys
import plotly.graph_objects as go

# -----------------------------
# CONFIGURATION
# -----------------------------
CONFIG = {
    "input_file": "waypoints_real_2_vert_soft.txt",
    "line_color": "red"  # Can use standard color names or hex codes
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
    color = config["line_color"]

    # Create the 3D trace
    trace = go.Scatter3d(
        x=xs,
        y=ys,
        z=zs,
        mode='lines+markers',
        marker=dict(
            size=3,
            color=color,
        ),
        line=dict(
            color=color,
            width=2
        )
    )

    fig = go.Figure(data=[trace])

    # Update layout for proper axis labels and title
    fig.update_layout(
        title="3D Waypoint Trajectory",
        scene=dict(
            xaxis_title='X (m)',
            yaxis_title='Y (m)',
            zaxis_title='Z (m)'
        ),
        margin=dict(l=0, r=0, b=0, t=40) # Tight margins so the plot fills the screen
    )

    # Save as an interactive HTML file
    fig.write_html(out_path)
    
    # If you want it to automatically pop open in your browser when you run the script, 
    # uncomment the line below:
    # fig.show()

def main(config):
    path = config["input_file"]
    
    if not os.path.exists(path):
        print(f"File not found: {path}")
        sys.exit(2)

    xs, ys, zs = load_waypoints(path)
    if not xs:
        print("No waypoints found in file.")
        sys.exit(1)

    # Generate the output filename by replacing the .txt extension with .html
    out_html = os.path.splitext(path)[0] + '.html'
    
    plot_and_save(xs, ys, zs, out_html, config)
    print(f"Saved interactive 3D plot to {out_html} ({len(xs)} points)")

# -----------------------------
# RUN
# -----------------------------
if __name__ == '__main__':
    main(CONFIG)