import random
import math
import matplotlib.pyplot as plt

# -----------------------------
# CONFIG
# -----------------------------

CONFIG = {
    # ===== TRAJECTORY SEGMENTS =====
    "num_segments": 30, #200 for new DAgger datasets, 100 for validation

    # ===== SPATIAL BOUNDS =====
    "x_min": -20, #-45
    "x_max": 20, #45
    "y_min": -20, #-45
    "y_max": 20, #45
    "z_min": 12, #3
    "z_max": 20, #30

    # ===== ALTITUDE (Z) CONFIGURATION =====
    "z_segment_length": {
        "min": 2,
        "max": 10,
    },
    "z_change": {
        "up": (2, 5),
        "down": (2, 5),
        "flat": (-0.0, 0.0),
    },
    "z_trend_probabilities": {
        "up": 0.15, #0.15
        "down": 0.15, #0.15
        "flat": 0.7, #0.7
    },

    # ===== ALTITUDE INTERPOLATION =====
    "interpolation_probabilities": {
        "linear": 0.4,
        "sigmoid": 0.6,
    },
    "easing_power": 2.0,

    # ===== REPULSION  SETTINGS =====
    "repulsion": {
    "strength": 5.0,
    "margin": 15.0,    # how close to wall before push activates
    "exponent": 1.5,   # 1=soft, 2=pushy, 3+=very steep push
    },

    # ===== MANEUVER PROBABILITIES =====
    "maneuver_probabilities": {
        "straight": 2.0, #2.0/1.0
        "turn": 1.0,    #1.0/1.0
        "eight": 0.01,  #0.01/1.0
        "spiral": 0.01, #0.01/1.0
    },

    # ===== STRAIGHT =====
    "straight": {
        "resolution": 4,
        "length_min": -10,
        "length_max": 10,
    },

    # ===== TURN =====
    "turn": {
        "resolution": 5,
        "angle_min": 0.5,
        "angle_max": 5.2,
        "radius_min": 0.5,
        "radius_max": 12,
    },

    # ===== EIGHT =====
    "eight": {
        "resolution": 10,
        "size_min": 2.0,
        "size_max": 15,
    },

    # ===== SPIRAL =====
    "spiral": {
        "resolution": 15,
        "radius_min": 0.4,
        "radius_max": 15,
        "turns_min": 0.4,
        "turns_max": 3,
    },
}

# -----------------------------
# UTILITIES
# -----------------------------

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def weighted_choice(weight_dict):
    labels = list(weight_dict.keys())
    weights = list(weight_dict.values())
    return random.choices(labels, weights=weights, k=1)[0]

def ease_in_out_power(t, power=2.0):
    if t < 0.5:
        return (2 * t) ** power / 2
    else:
        return 1 - ((-2 * t + 2) ** power) / 2

def sigmoid_interpolate(start, end, t, power=2.0):
    eased_t = ease_in_out_power(t, power)
    return start + (end - start) * eased_t

def linear_interpolate(start, end, t):
    return start + (end - start) * t


# ----------------------------------------------------
# BORDER REPULSION
# ----------------------------------------------------

def apply_border_repulsion(x, y, cfg):
    """
    Tunable repulsive field near borders.
    strength : how strong the push is
    margin   : distance from border where repulsion activates
    exponent : curve shape (1=linear, 2=quadratic, 3=cubic…)
    """
    strength = cfg["repulsion"]["strength"]
    margin   = cfg["repulsion"]["margin"]
    expo     = cfg["repulsion"]["exponent"]

    def repel(coord, lo, hi):
        dist_left  = coord - lo
        dist_right = hi - coord
        force = 0.0

        # Repel from left boundary
        if dist_left < margin:
            ratio = (margin - dist_left) / margin     # 0 → 1
            force += (ratio ** expo)

        # Repel from right boundary
        if dist_right < margin:
            ratio = (margin - dist_right) / margin
            force -= (ratio ** expo)

        return coord + force * strength

    new_x = repel(x, cfg["x_min"], cfg["x_max"])
    new_y = repel(y, cfg["y_min"], cfg["y_max"])

    # Safety clamp
    new_x = clamp(new_x, cfg["x_min"], cfg["x_max"])
    new_y = clamp(new_y, cfg["y_min"], cfg["y_max"])

    return new_x, new_y


# -----------------------------
# XY MANEUVERS (WITH REPULSION)
# -----------------------------

def generate_straight(x, y, cfg):
    res = cfg["straight"]["resolution"]
    dx = random.uniform(cfg["straight"]["length_min"], cfg["straight"]["length_max"])
    dy = random.uniform(cfg["straight"]["length_min"], cfg["straight"]["length_max"])

    xs, ys = [], []
    for i in range(res):
        t = i / (res - 1)
        px = x + dx * t
        py = y + dy * t
        px, py = apply_border_repulsion(px, py, cfg)
        xs.append(px)
        ys.append(py)

    return xs, ys


def generate_turn(x, y, cfg):
    res = cfg["turn"]["resolution"]
    radius = random.uniform(cfg["turn"]["radius_min"], cfg["turn"]["radius_max"])
    angle = random.uniform(cfg["turn"]["angle_min"], cfg["turn"]["angle_max"])
    direction = random.choice([1, -1])

    xs, ys = [], []
    for i in range(res):
        a = angle * (i / (res - 1))
        px = x + radius * math.cos(a) * direction
        py = y + radius * math.sin(a)
        px, py = apply_border_repulsion(px, py, cfg)
        xs.append(px)
        ys.append(py)

    return xs, ys


def generate_eight(x, y, cfg):
    res = cfg["eight"]["resolution"]
    size = random.uniform(cfg["eight"]["size_min"], cfg["eight"]["size_max"])

    xs, ys = [], []
    for i in range(res):
        a = 2 * math.pi * (i / (res - 1))
        px = x + size * math.sin(a)
        py = y + size * math.sin(a) * math.cos(a)
        px, py = apply_border_repulsion(px, py, cfg)
        xs.append(px)
        ys.append(py)

    return xs, ys


def generate_spiral(x, y, cfg):
    res = cfg["spiral"]["resolution"]
    r_start = random.uniform(cfg["spiral"]["radius_min"], cfg["spiral"]["radius_max"])
    r_end = random.uniform(1, r_start)
    turns = random.uniform(cfg["spiral"]["turns_min"], cfg["spiral"]["turns_max"])

    xs, ys = [], []
    for i in range(res):
        a = turns * 2 * math.pi * (i / (res - 1))
        r = r_start + (r_end - r_start) * (i / (res - 1))
        px = x + r * math.cos(a)
        py = y + r * math.sin(a)
        px, py = apply_border_repulsion(px, py, cfg)
        xs.append(px)
        ys.append(py)

    return xs, ys


MANEUVERS = {
    "straight": generate_straight,
    "turn": generate_turn,
    "eight": generate_eight,
    "spiral": generate_spiral,
}

# -----------------------------
# Z GENERATION
# -----------------------------

def generate_smooth_z(num_points, cfg, start_z=None):
    if start_z is not None:
        z = start_z
    else:
        z = random.uniform(cfg["z_min"], cfg["z_max"])
    zs = [z]

    seg_min = cfg["z_segment_length"]["min"]
    seg_max = cfg["z_segment_length"]["max"]

    while len(zs) < num_points:

        seg_len = random.randint(seg_min, seg_max)
        trend = weighted_choice(cfg["z_trend_probabilities"])

        if trend == "up":
            target_z = z + random.uniform(*cfg["z_change"]["up"])
        elif trend == "down":
            target_z = z - random.uniform(*cfg["z_change"]["down"])
        else:
            target_z = z + random.uniform(*cfg["z_change"]["flat"])

        target_z = clamp(target_z, cfg["z_min"], cfg["z_max"])
        interp = weighted_choice(cfg["interpolation_probabilities"])

        segment = []
        for i in range(seg_len):
            t = i / max(1, seg_len - 1)
            if interp == "sigmoid":
                val = sigmoid_interpolate(z, target_z, t, cfg["easing_power"])
            else:
                val = linear_interpolate(z, target_z, t)
            segment.append(val)

        zs.extend(segment)
        z = target_z

    return zs[:num_points]


# -----------------------------
# TRAJECTORY GENERATION
# -----------------------------

def generate_agile_trajectory(cfg):
    x, y, z = 0.0, 0.0, 15.0
    all_x, all_y = [], []
    sequence = []

    for _ in range(cfg["num_segments"]):
        name = weighted_choice(cfg["maneuver_probabilities"])
        sequence.append(name)

        xs, ys = MANEUVERS[name](x, y, cfg)
        all_x.extend(xs)
        all_y.extend(ys)

        x, y = xs[-1], ys[-1]

    zs = generate_smooth_z(len(all_x), cfg, start_z=z)
    waypoints = list(zip(all_x, all_y, zs))

    return waypoints, sequence


# -----------------------------
# VISUALIZATION
# -----------------------------

def plot_trajectory_2d(waypoints):
    xs = [p[0] for p in waypoints]
    ys = [p[1] for p in waypoints]
    zs = [p[2] for p in waypoints]

    plt.figure(figsize=(14, 6))

    # XY
    plt.subplot(1, 2, 1)
    plt.plot(xs, ys)
    plt.title("XY (top-down)")
    plt.xlabel("X [m]"); plt.ylabel("Y [m]")
    plt.axis("equal"); plt.grid(True)

    # XZ
    plt.subplot(1, 2, 2)
    plt.plot(xs, zs)
    plt.title("XZ (side)")
    plt.xlabel("X [m]"); plt.ylabel("Z [m]")
    plt.grid(True)

    plt.tight_layout()
    plt.show()


# -----------------------------
# RUN
# -----------------------------

waypoints, sequence = generate_agile_trajectory(CONFIG)

# remove duplicates
cleaned = []
for i in range(len(waypoints)):
    if i == 0:
        cleaned.append(waypoints[i])
    else:
        dx = abs(waypoints[i][0] - waypoints[i-1][0])
        dy = abs(waypoints[i][1] - waypoints[i-1][1])
        dz = abs(waypoints[i][2] - waypoints[i-1][2])
        if dx + dy + dz > 0.05:
            cleaned.append(waypoints[i])

waypoints = cleaned

with open("waypoints.txt", "w") as f:
    for p in waypoints:
        f.write(f" - [{p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}]\n")

plot_trajectory_2d(waypoints)
