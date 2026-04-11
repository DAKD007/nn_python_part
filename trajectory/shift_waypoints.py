import json
import os
import math

# -----------------------------
# CONFIGURATION
# -----------------------------
CONFIG = {
    "input_file": "waypoints_comp_1.txt",
    "output_file": "shiftRot_waypoints_comp_1.txt",
    
    # Define how much to shift each axis (in meters)
    "shift": {
        "x": -10.0,   # Shifts X
        "y": -15.0,   # Leaves Y
        "z": 12.0    # Shifts Z
    },

    # Define rotation around the Z axis (in degrees), centered on the starting waypoint
    "rotation_z_deg": -45.0
}

# -----------------------------
# SHIFT & ROTATE LOGIC
# -----------------------------
def process_waypoints(config):
    in_file = config["input_file"]
    out_file = config["output_file"]
    
    shift_x = config["shift"]["x"]
    shift_y = config["shift"]["y"]
    shift_z = config["shift"]["z"]
    
    rotation_deg = config.get("rotation_z_deg", 0.0)
    
    # Convert rotation from degrees to radians for math functions
    theta = math.radians(rotation_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    if not os.path.exists(in_file):
        print(f"Error: Could not find '{in_file}'. Make sure the input file exists!")
        return

    original_points = []

    # 1. Read and parse all original waypoints
    with open(in_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            list_str = line.lstrip("- ")
            try:
                pt = json.loads(list_str)
                original_points.append(pt)
            except json.JSONDecodeError:
                print(f"Skipping unparseable line: {line}")

    if not original_points:
        print("No valid waypoints found in the file.")
        return

    shifted_points = []

    # 2. First Operation: SHIFT
    for pt in original_points:
        shifted_x = pt[0] + shift_x
        shifted_y = pt[1] + shift_y
        shifted_z = pt[2] + shift_z
        shifted_points.append((shifted_x, shifted_y, shifted_z))

    # 3. Establish the new pivot point (the shifted first waypoint)
    pivot_x = shifted_points[0][0]
    pivot_y = shifted_points[0][1]

    final_points = []

    # 4. Second Operation: ROTATE (around the new pivot)
    for pt in shifted_points:
        x, y, z = pt[0], pt[1], pt[2]
        
        # Translate point so the pivot is temporarily at the origin (0,0)
        rel_x = x - pivot_x
        rel_y = y - pivot_y
        
        # Apply 2D rotation matrix around the Z-axis
        rot_x = (rel_x * cos_t) - (rel_y * sin_t)
        rot_y = (rel_x * sin_t) + (rel_y * cos_t)
        
        # Translate back to the new pivot position
        final_x = rot_x + pivot_x
        final_y = rot_y + pivot_y
        final_z = z # Z is unaffected by a Z-axis rotation
        
        final_points.append((final_x, final_y, final_z))

    # 5. Write the newly processed waypoints
    with open(out_file, "w") as f:
        for p in final_points:
            f.write(f" - [{p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}]\n")

    print(f"Successfully processed {len(final_points)} waypoints!")
    print(f"Applied Offsets  -> X: {shift_x}, Y: {shift_y}, Z: {shift_z}")
    print(f"Applied Rotation -> Z: {rotation_deg} degrees")
    print(f"Saved to: {out_file}")

# -----------------------------
# RUN
# -----------------------------
if __name__ == "__main__":
    process_waypoints(CONFIG)