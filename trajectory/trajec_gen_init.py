import random
import math
import matplotlib.pyplot as plt

from bias_check import analyze, print_report

# -----------------------------
# CONFIG
# -----------------------------

CONFIG = {
    # ===== TRAJECTORY SEGMENTS =====
    "num_segments": 100, #200 for new DAgger datasets, 100 for validation
    "seed": None,        # int for a reproducible trajectory

    # ===== BIAS CONTROL =====
    "debias": {
        "enabled": True,             # False = original generator behaviour (all options below ignored)
        "random_orientation": True,  # randomly rotate + mirror every maneuver (removes built-in direction/chirality)
        "balanced_sampling": True,   # per maneuver type: exactly equal mirrored/normal counts and rotations
                                     # spread evenly over the circle, shuffled over the whole trajectory
        "best_of_n": 100,            # generate N candidates, keep the least biased one (1 = off), ~3 ms each
        "centroid_weight": 0.25,     # weight of the xy centroid offset (fraction of half box) in the score; 0 = ignore
        "balance_z": True,          # z trend counts exactly match z_trend_probabilities over the whole
                                     # trajectory (shuffled), and altitude balance around z_reference is scored
        "z_reference": None,         # altitude for the z balance; None = middle of z bounds
    },
    "bias_report": True,             # print bias metrics of the final trajectory

    # ===== SPATIAL BOUNDS =====
    "x_min": -45, #-45
    "x_max": 45, #45
    "y_min": -45, #-45
    "y_max": 45, #45
    "z_min": 3, #3
    "z_max": 30, #30

    # ===== START POSITION =====
    "start": (0.0, 0.0, 15.0),  # (x, y, z) the trajectory starts from

    # ===== ALTITUDE (Z) CONFIGURATION =====
    "z_segment_length": {
        "min": 2,
        "max": 7,
    },
    "z_change": {
        "up": (2, 5),
        "down": (2, 5),
        "flat": (-0.0, 0.0),
    },
    "z_trend_probabilities": {
        "up": 0.3, #0.15
        "down": 0.3, #0.15
        "flat": 0.4, #0.7
    },

    # ===== ALTITUDE INTERPOLATION =====
    "interpolation_probabilities": {
        "linear": 0.3,
        "sigmoid": 0.45,
        "step": 0.25,    # sudden jump, then hold for the rest of the segment
    },
    "easing_power": 2.0,
    "z_step": {
        "length": (1, 2),   # waypoints over which the jump happens
        "change": (4, 10),  # |dz| of a jump (replaces z_change up/down)
    },

    # ===== REPULSION  SETTINGS =====
    "repulsion": {
    "strength": 5.0,
    "margin": 15.0,    # How close to wall before push activates
    "exponent": 1.5,   # 1=soft, 2=pushy, 3+=very steep push
    },

    # ===== MANEUVER PROBABILITIES =====
    "maneuver_probabilities": {
        "straight": 2.0, #2.0/1.0
        "turn": 1.0,    #1.0/1.0
        "eight": 0.1,  #0.01/1.0
        "spiral": 0.1, #0.01/1.0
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


# -----------------------------
# BIAS CONTROL
# -----------------------------

def debias_on(cfg, key):
    return cfg["debias"]["enabled"] and cfg["debias"][key]


# Balancing is done over the whole trajectory, not in small windows: all draws of one kind
# are dealt from a single exactly balanced, shuffled list. Totals come out balanced, while
# consecutive draws stay almost independent (e.g. left-left-left remains possible).

def balanced_shuffle(items, n):
    """n draws spread evenly over items (remainder picked at random, no repeats), shuffled."""
    out = list(items) * (n // len(items)) + random.sample(list(items), n % len(items))
    random.shuffle(out)
    return out


def balanced_weighted(weight_dict, n):
    """n draws with counts as close as possible to n * weight (largest share floored,
    remainder picked at random without repeats), shuffled."""
    total = sum(weight_dict.values())
    out = [k for k, w in weight_dict.items() for _ in range(int(n * w / total))]
    out += random.sample(list(weight_dict), n - len(out))
    random.shuffle(out)
    return out


class OrientationSampler:
    """Rotation angle and mirror sign for each maneuver of a pre-drawn sequence."""

    def __init__(self, cfg, names):
        self.random = debias_on(cfg, "random_orientation")
        self.balanced = debias_on(cfg, "balanced_sampling")
        self.counts = {name: names.count(name) for name in set(names)}
        self.plans = {}
        if self.random and self.balanced:
            for name, n in self.counts.items():
                # One angle sector of width 2*pi/n per occurrence, in random order
                self.plans[name] = list(zip(balanced_shuffle(range(n), n),
                                            balanced_shuffle([1, -1], n)))

    def sample(self, name):
        if not self.random:
            # Original behaviour: fixed orientation, only turns pick a side
            return 0.0, (random.choice([1, -1]) if name == "turn" else 1)
        if self.balanced:
            sector, mirror = self.plans[name].pop()
            return (sector + random.random()) * 2 * math.pi / self.counts[name], mirror
        return random.uniform(0, 2 * math.pi), random.choice([1, -1])


# ----------------------------------------------------
# BORDER REPULSION
# ----------------------------------------------------

def apply_border_repulsion(x, y, cfg):
    """
    Tunable repulsive field near borders.
    strength : how strong the push is
    margin   : distance from border where repulsion activates
    exponent : curve shape (1=linear, 2=quadratic, 3=cubic...)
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
            ratio = (margin - dist_left) / margin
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
# Each maneuver returns offsets in a canonical frame (turn/spiral counter-clockwise);
# place() mirrors, rotates and translates them, then applies border repulsion.

def place(offsets, x, y, theta, mirror, cfg):
    c, s = math.cos(theta), math.sin(theta)
    xs, ys = [], []
    for ox, oy in offsets:
        ox *= mirror
        px = x + c * ox - s * oy
        py = y + s * ox + c * oy
        px, py = apply_border_repulsion(px, py, cfg)
        xs.append(px)
        ys.append(py)

    return xs, ys


def generate_straight(cfg):
    res = cfg["straight"]["resolution"]
    dx = random.uniform(cfg["straight"]["length_min"], cfg["straight"]["length_max"])
    dy = random.uniform(cfg["straight"]["length_min"], cfg["straight"]["length_max"])

    return [(dx * i / (res - 1), dy * i / (res - 1)) for i in range(res)]


def generate_turn(cfg):
    res = cfg["turn"]["resolution"]
    radius = random.uniform(cfg["turn"]["radius_min"], cfg["turn"]["radius_max"])
    angle = random.uniform(cfg["turn"]["angle_min"], cfg["turn"]["angle_max"])

    offsets = []
    for i in range(res):
        a = angle * (i / (res - 1))
        offsets.append((radius * math.cos(a), radius * math.sin(a)))

    return offsets


def generate_eight(cfg):
    res = cfg["eight"]["resolution"]
    size = random.uniform(cfg["eight"]["size_min"], cfg["eight"]["size_max"])

    offsets = []
    for i in range(res):
        a = 2 * math.pi * (i / (res - 1))
        offsets.append((size * math.sin(a), size * math.sin(a) * math.cos(a)))

    return offsets


def generate_spiral(cfg):
    res = cfg["spiral"]["resolution"]
    r_start = random.uniform(cfg["spiral"]["radius_min"], cfg["spiral"]["radius_max"])
    r_end = random.uniform(1, r_start)
    turns = random.uniform(cfg["spiral"]["turns_min"], cfg["spiral"]["turns_max"])

    offsets = []
    for i in range(res):
        a = turns * 2 * math.pi * (i / (res - 1))
        r = r_start + (r_end - r_start) * (i / (res - 1))
        offsets.append((r * math.cos(a), r * math.sin(a)))

    return offsets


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

    # Segment lengths are drawn up front so the number of z segments is known for balancing
    seg_lens = []
    while 1 + sum(seg_lens) < num_points:
        seg_lens.append(random.randint(seg_min, seg_max))

    if debias_on(cfg, "balance_z"):
        trends = balanced_weighted(cfg["z_trend_probabilities"], len(seg_lens))
    else:
        trends = [weighted_choice(cfg["z_trend_probabilities"]) for _ in seg_lens]

    for seg_len, trend in zip(seg_lens, trends):

        interp = weighted_choice(cfg["interpolation_probabilities"])

        if interp == "step" and trend != "flat":
            change = random.uniform(*cfg["z_step"]["change"])
        else:
            change = random.uniform(*cfg["z_change"][trend])

        target_z = z - change if trend == "down" else z + change
        target_z = clamp(target_z, cfg["z_min"], cfg["z_max"])

        # Steps reach the target within a few waypoints and hold; ramps use the whole segment
        if interp == "step":
            ramp_len = min(random.randint(*cfg["z_step"]["length"]), seg_len)
        else:
            ramp_len = seg_len

        # Start at i=1: the i=0 point equals the previous segment's last point
        segment = []
        for i in range(1, seg_len + 1):
            t = min(1.0, i / ramp_len)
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
    x, y, z = cfg["start"]
    all_x, all_y = [], []
    sequence = []  # (maneuver name, mirror sign)

    # Maneuvers are drawn up front so orientations can be balanced over the whole trajectory
    names = [weighted_choice(cfg["maneuver_probabilities"]) for _ in range(cfg["num_segments"])]
    orient = OrientationSampler(cfg, names)

    for name in names:
        theta, mirror = orient.sample(name)
        sequence.append((name, mirror))

        xs, ys = place(MANEUVERS[name](cfg), x, y, theta, mirror, cfg)
        all_x.extend(xs)
        all_y.extend(ys)

        x, y = xs[-1], ys[-1]

    zs = generate_smooth_z(len(all_x), cfg, start_z=z)
    waypoints = remove_duplicates(list(zip(all_x, all_y, zs)))

    return waypoints, sequence


def remove_duplicates(waypoints, tol=0.05):
    cleaned = [waypoints[0]]
    for prev, p in zip(waypoints, waypoints[1:]):
        if sum(abs(a - b) for a, b in zip(p, prev)) > tol:
            cleaned.append(p)
    return cleaned


def generate_least_biased(cfg):
    """Best-of-N: generate candidates and keep the one with the lowest bias score."""
    n = cfg["debias"]["best_of_n"] if cfg["debias"]["enabled"] else 1
    z_ref = cfg["debias"]["z_reference"]
    if z_ref is None:
        z_ref = (cfg["z_min"] + cfg["z_max"]) / 2
    xy_bounds = (cfg["x_min"], cfg["x_max"], cfg["y_min"], cfg["y_max"])
    centroid_weight = cfg["debias"]["centroid_weight"] if cfg["debias"]["enabled"] else 0.0
    candidates = []
    for _ in range(max(1, n)):
        waypoints, sequence = generate_agile_trajectory(cfg)
        stats = analyze(waypoints, include_z=debias_on(cfg, "balance_z"), z_ref=z_ref,
                        xy_bounds=xy_bounds, centroid_weight=centroid_weight)
        candidates.append((stats, waypoints, sequence))
    return min(candidates, key=lambda c: c[0]["score"])


def print_orientation_counts(sequence):
    print("  maneuver orientation       : " + ", ".join(
        f"{name} {sum(m == 1 for n, m in sequence if n == name)} normal"
        f" / {sum(m == -1 for n, m in sequence if n == name)} mirrored"
        for name in MANEUVERS if any(n == name for n, _ in sequence)))


# -----------------------------
# VISUALIZATION
# -----------------------------

def plot_trajectory_2d(waypoints):
    xs = [p[0] for p in waypoints]
    ys = [p[1] for p in waypoints]
    zs = [p[2] for p in waypoints]

    # Cumulative 3D path length along the trajectory
    dist = [0.0]
    for a, b in zip(waypoints, waypoints[1:]):
        dist.append(dist[-1] + math.dist(a, b))

    plt.figure(figsize=(14, 6))

    # XY
    plt.subplot(1, 2, 1)
    plt.plot(xs, ys)
    plt.title("XY (top-down)")
    plt.xlabel("X [m]"); plt.ylabel("Y [m]")
    plt.axis("equal"); plt.grid(True)

    # Z along path
    plt.subplot(1, 2, 2)
    plt.plot(dist, zs, marker=".", markersize=3)
    plt.title("Z along path")
    plt.xlabel("Distance travelled [m]"); plt.ylabel("Z [m]")
    plt.grid(True)

    plt.tight_layout()
    plt.show()


# -----------------------------
# RUN
# -----------------------------

if CONFIG["seed"] is not None:
    random.seed(CONFIG["seed"])

stats, waypoints, sequence = generate_least_biased(CONFIG)

if CONFIG["bias_report"]:
    print_report(stats)
    print_orientation_counts(sequence)

with open("waypoints.txt", "w") as f:
    for p in waypoints:
        f.write(f" - [{p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}]\n")

plot_trajectory_2d(waypoints)
