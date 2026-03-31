import random
import math
import matplotlib.pyplot as plt

# -----------------------------
# CONFIG
# -----------------------------

CONFIG = {
    "num_segments": 200,
    
    # Starting coordinates
    "start_pos": {"x": 10.0, "y": 15.0, "z": 1.5},

    # Spatial Bounds
    "bounds": {
        "x_min": -45.0, "x_max": 45.0,
        "y_min": -45.0, "y_max": 45.0,
        "z_min": 1.0,   "z_max": 20.0
    },
    
    # Maneuver properties
    "straight_len": {"min": 2.0, "max": 10.0},
    "turn_radius": {"min": 0.5, "max": 8.0},
    "turn_angle": {"min": math.pi/4, "max": 2*math.pi}, # 45 to 360 degrees
    
    # Resolutions
    "res_straight": 3,  # Start and end points only
    "res_turn": 6,     # Higher resolution for curves
    
    # State transition probabilities
    "prob_horiz_to_vert": 0.5, # Chance to switch to vertical flight
    "prob_vert_to_horiz": 0.8, # Chance to level out into horizontal flight
}

# -----------------------------
# UTILITIES
# -----------------------------

def is_in_bounds(xs, ys, zs, cfg):
    """Checks if a proposed list of coordinates stays strictly inside the limits."""
    b = cfg["bounds"]
    for x, y, z in zip(xs, ys, zs):
        if x < b["x_min"] or x > b["x_max"]: return False
        if y < b["y_min"] or y > b["y_max"]: return False
        if z < b["z_min"] or z > b["z_max"]: return False
    return True

# -----------------------------
# 3D MANEUVERS
# -----------------------------

def generate_horiz_straight(x, y, z, heading, cfg):
    length = random.uniform(cfg["straight_len"]["min"], cfg["straight_len"]["max"])
    xs, ys, zs = [], [], []
    for i in range(cfg["res_straight"]):
        t = i / (cfg["res_straight"] - 1)
        dist = length * t
        xs.append(x + dist * math.cos(heading))
        ys.append(y + dist * math.sin(heading))
        zs.append(z)
    return xs, ys, zs, heading

def generate_horiz_turn(x, y, z, heading, cfg):
    radius = random.uniform(cfg["turn_radius"]["min"], cfg["turn_radius"]["max"])
    angle = random.uniform(cfg["turn_angle"]["min"], cfg["turn_angle"]["max"])
    direction = random.choice([1, -1]) 
    
    xs, ys, zs = [], [], []
    cx = x + radius * math.cos(heading + direction * math.pi/2)
    cy = y + radius * math.sin(heading + direction * math.pi/2)
    start_angle = heading - direction * math.pi/2
    
    for i in range(cfg["res_turn"]):
        t = i / (cfg["res_turn"] - 1)
        current_angle = start_angle + direction * angle * t
        xs.append(cx + radius * math.cos(current_angle))
        ys.append(cy + radius * math.sin(current_angle))
        zs.append(z)
        
    new_heading = heading + direction * angle
    return xs, ys, zs, new_heading

def generate_vert_straight(x, y, z, z_dir, cfg):
    length = random.uniform(cfg["straight_len"]["min"], cfg["straight_len"]["max"])
    xs, ys, zs = [], [], []
    for i in range(cfg["res_straight"]):
        t = i / (cfg["res_straight"] - 1)
        dist = length * t
        xs.append(x)
        ys.append(y)
        zs.append(z + z_dir * dist)
    return xs, ys, zs

# -----------------------------
# TRAJECTORY GENERATION
# -----------------------------

def generate_orthogonal_trajectory(cfg):
    x, y, z = cfg["start_pos"]["x"], cfg["start_pos"]["y"], cfg["start_pos"]["z"]
    heading = 0.0 
    z_dir = 1     
    state = "horizontal" 
    
    all_x, all_y, all_z = [x], [y], [z]
    
    for i in range(cfg["num_segments"]):
        accepted = False
        
        # Propose-and-Reject loop: Try up to 100 times to find a maneuver that fits
        for attempt in range(100):
            temp_state = state
            temp_heading = heading
            temp_z_dir = z_dir
            
            if temp_state == "horizontal":
                if i > 0 and random.random() < cfg["prob_horiz_to_vert"]:
                    temp_state = "vertical"
                    temp_z_dir = random.choice([1, -1])
                    xs, ys, zs = generate_vert_straight(x, y, z, temp_z_dir, cfg)
                else:
                    if random.choice(["straight", "turn"]) == "straight":
                        xs, ys, zs, temp_heading = generate_horiz_straight(x, y, z, temp_heading, cfg)
                    else:
                        xs, ys, zs, temp_heading = generate_horiz_turn(x, y, z, temp_heading, cfg)
                        
            elif temp_state == "vertical":
                if random.random() < cfg["prob_vert_to_horiz"]:
                    temp_state = "horizontal"
                    temp_heading = random.uniform(0, 2 * math.pi) 
                    if random.choice(["straight", "turn"]) == "straight":
                        xs, ys, zs, temp_heading = generate_horiz_straight(x, y, z, temp_heading, cfg)
                    else:
                        xs, ys, zs, temp_heading = generate_horiz_turn(x, y, z, temp_heading, cfg)
                else:
                    # If we stay vertical, keep the same direction we were already going
                    xs, ys, zs = generate_vert_straight(x, y, z, temp_z_dir, cfg)
            
            # Check if the proposed maneuver is entirely inside the bounding box
            if is_in_bounds(xs, ys, zs, cfg):
                state = temp_state
                heading = temp_heading
                z_dir = temp_z_dir
                accepted = True
                break
                
        if not accepted:
            print(f"Notice: Hit a corner at segment {i}. Stopping generation early to remain within bounds.")
            break
            
        all_x.extend(xs[1:])
        all_y.extend(ys[1:])
        all_z.extend(zs[1:])
        
        x, y, z = all_x[-1], all_y[-1], all_z[-1]
        
    return list(zip(all_x, all_y, all_z))

# -----------------------------
# VISUALIZATION
# -----------------------------

def plot_trajectory_3d(waypoints, cfg):
    xs = [p[0] for p in waypoints]
    ys = [p[1] for p in waypoints]
    zs = [p[2] for p in waypoints]

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    ax.plot(xs, ys, zs, label='Trajectory', color='b', linewidth=2, zorder=1)
    ax.scatter(xs, ys, zs, color='k', s=15, label='Waypoints', zorder=2) 
    
    ax.scatter([xs[0]], [ys[0]], [zs[0]], color='g', s=100, label='Start', zorder=3)
    ax.scatter([xs[-1]], [ys[-1]], [zs[-1]], color='r', s=100, label='End', zorder=3)
    
    # Draw wireframe bounding box for visualization
    b = cfg["bounds"]
    for z_plane in [b["z_min"], b["z_max"]]:
        ax.plot([b["x_min"], b["x_max"], b["x_max"], b["x_min"], b["x_min"]],
                [b["y_min"], b["y_min"], b["y_max"], b["y_max"], b["y_min"]],
                [z_plane, z_plane, z_plane, z_plane, z_plane], color='gray', linestyle='--', alpha=0.3)
    for x_edge, y_edge in zip([b["x_min"], b["x_max"], b["x_max"], b["x_min"]], 
                              [b["y_min"], b["y_min"], b["y_max"], b["y_max"]]):
        ax.plot([x_edge, x_edge], [y_edge, y_edge], [b["z_min"], b["z_max"]], color='gray', linestyle='--', alpha=0.3)
    
    ax.set_title("Bounded 3D Orthogonal Flight Trajectory")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Altitude (Z) [m]")
    ax.legend()
    
    ax.set_xlim(b["x_min"] - 5, b["x_max"] + 5)
    ax.set_ylim(b["y_min"] - 5, b["y_max"] + 5)
    ax.set_zlim(0, b["z_max"] + 5)

    plt.show()

# -----------------------------
# RUN
# -----------------------------

if __name__ == "__main__":
    waypoints = generate_orthogonal_trajectory(CONFIG)

    with open("waypoints.txt", "w") as f:
        for p in waypoints:
            f.write(f" - [{p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}]\n")

    plot_trajectory_3d(waypoints, CONFIG)