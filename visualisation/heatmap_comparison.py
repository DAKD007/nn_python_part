"""Compare a master controller log against one or more approximations of it.

Every dataset is a TorchScript file holding one logged flight. The first entry of
DATASET_CONFIG is the master (usually NMPC), the rest are the approximations
compared against it. Outputs, written to the current directory:

    trajectory_comparison.html      3D trajectories, coloured by tracking error
    top_down_trajectories.svg       X-Y view with heading arrows
    tracking_*.svg                  per-metric error plots over time
    computation_time.svg            solver / inference time
    thrust_*.svg, body_rates_*.svg  control output smoothness
    stats.txt                       the numbers behind the plots
    stats_dashboard.html            the same numbers, one metric at a time, side by side
"""

import math
import os

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import torch
from scipy.spatial.transform import Rotation as R

from stats_dashboard import StatsCollector, write_dashboard

# ==============================================================================
# CONFIGURATION
# ==============================================================================
DATA_FOLDER = "/home/horna/nmpc_workspace/src/fast_nmpc/packages/controller_module/data/"

QUAT_FORMAT = 'wxyz'

MAX_ERROR_THRESHOLD = 1.0

CSV_DT = 0.01                   # [s] csv_tracker time_delta
CLOCK_MATCH_TOL = 0.05          # [m] a ref_state further than this from the CSV (e.g. fly-to-start) carries no time
CLOCK_VEL_TOL = 0.5             # [m/s] ...and so does one whose velocity disagrees with the CSV row
CLOCK_MIN_SPEED = 0.5           # [m/s] slower than this the CSV rows are too close together to tell apart
CLOCK_EDGE_STEPS = 100          # control steps next to each end of the trajectory the hover's rate is taken from
PATH_SEARCH_SPAN_S = 3.0        # [s] how far along the CSV the path error may slide from the reference point

# Statistics output
STATS_FILENAME = "stats.txt"
DASHBOARD_FILENAME = "stats_dashboard.html"
STATS_WINDOW = "padded"                     # 'padded' (same span as the plots) | 'moving' | 'full'
POS_ERROR_THRESHOLDS = [0.1, 0.25, 0.5]     # [m] steps counted outside these 3D error bounds
TRACK_FRAME_MIN_SPEED = 0.5                 # [m/s] min reference speed for the along/cross-track split
SPEED_BINS = [0.0, 2.0, 4.0, 6.0, np.inf]   # [m/s] reference speed buckets for the error-vs-speed table

ARROW_INTERVAL_3D = 40
ARROW_INTERVAL_2D = 80
ARROW_SIZE_3D = 0.2
ARROW_SCALE_2D = 50

HOVER_PAD_START_S = 2.0         # [s] the 'padded' window starts this long before the trajectory...
HOVER_PAD_END_S = 3.5           # [s] ...and ends this long after it, the same span for every run

COMP_MEDIAN_WINDOW = 55 # Computation time median window
SMOOTH_ERROR = True
ERROR_MEDIAN_WINDOW = 11
SMOOTH_THRUST = True
THRUST_MEDIAN_WINDOW = 3
SMOOTH_BRATES = True
BRATES_MEDIAN_WINDOW = 3

MARKER_SIZE_3D = 4
MARKER_SIZE_2D = 30

COLORS_2D = ['red', 'green', 'orange', 'purple']

# Dashboard series colours, (light mode, dark mode) per run in DATASET_CONFIG order.
# Colour-blind checked as a set; to make the SVG plots match, set
# COLORS_2D = [c[0] for c in DASHBOARD_COLORS[1:]] above.
DASHBOARD_COLORS = [
    ('#2a78d6', '#3987e5'),     # blue    - master
    ('#eb6834', '#d95926'),     # orange
    ('#1baf7a', '#199e70'),     # aqua
    ('#eda100', '#c98500'),     # yellow
    ('#e87ba4', '#d55181'),     # magenta
    ('#4a3aa7', '#9085e9'),     # violet
]
COLOR_LOW_T = 'cyan'
COLOR_HIGH_T = 'red'
COLOR_HIGH_R = 'orange'

# (flag key, colour, legend label) - constraint violations, drawn in both the 3D and 2D views
VIOLATIONS = [
    ('lt_idx', COLOR_LOW_T, 'Viol: Low Thrust'),
    ('ht_idx', COLOR_HIGH_T, 'Viol: High Thrust'),
    ('hr_idx', COLOR_HIGH_R, 'Viol: High Rates'),
]

# The trajectory every run flew, as the csv_tracker read it. The tracker publishes the row for the
# current ROS time (one row per CSV_DT), so the row a logged ref_state sits on tells when that sample
# was taken: this is the time base of every run (the logs are not reliably 100 Hz), and the CSV
# points are the path the geometric path error is measured against.
REFERENCE_CSV = "~/git/fast_nmpc/.gitman/csv_tracker/trajectories/myTrajs/RL_val_4g.csv"
DATASET_CONFIG = {

    "compGazebo_RLTraj_NMPC_4g.pt":
    {
        "shift": [0.0, 0.0, 0.0],
        "cut": 1500,
        "rotate_z_deg": 0.0,
        "legend_name": "NMPC"
    },
    "compGazebo_RLTraj_PPO_63_4g.pt":
    {
        "shift": [0.0, 0.0, 0.0],
        "cut": 900,
        "rotate_z_deg": 0.0,
        "legend_name": "RL_63"
    },
    #"compGazebo_PPO_65_4g.pt":
    #{
    #    "shift": [0.0, 0.0, 0.0],
    #    "cut": 1000,
    #    "rotate_z_deg": 0.0,
    #    "legend_name": "RL_65"
    #},
    #"compGazebo_PPO_71_4g.pt":
    #{
    #    "shift": [0.0, 0.0, 0.0],
    #    "cut": 1500,
    #    "rotate_z_deg": 0.0,
    #    "legend_name": "RL_71"
    #},
    "~/IL_RL_ws/src/rl_controller/data/compGazebo_RL_76_4g.pt":
    {
        "shift": [0.0, 0.0, 0.0],
        "cut": 500,
        "rotate_z_deg": 0.0,
        "legend_name": "RL_74"
    },
    "compGazebo_RLTraj_IL_4g.pt":
    {
        "shift": [0.0, 0.0, 0.0],
        "cut": 500,
        "rotate_z_deg": 0.0,
        "legend_name": "IL"
    },



    #"~/python_wsc/nn_project/helpers/compRealFlight_2_simpRealFlight_soft_3g.pt":
    #{
    #    "shift": [0.0, 0.0, 0.0],
    #    "cut": 0,
    #    "rotate_z_deg": 0.0,
    #    "legend_name": "simple state NN"
    #}
    #"compGazebo_2_nmpc_4g.pt":
    #{
    #    "shift": [0.0, 0.0, 0.0],
    #    "cut": 1600,
    #    "rotate_z_deg": 0.0,
    #    "legend_name": "Gazebo 4G"
    #}
}

file_list = list(DATASET_CONFIG.keys())

# ==============================================================================
# DATA LOADING
# ==============================================================================
class IDX:
    POS = slice(0, 3)
    ATT = slice(3, 7)
    VEL = slice(7, 10)
    OME = slice(10, 13)
    SIZE = 13

# canonical name -> the names it may show up under in a logged module (older logs differ)
LOG_KEYS = {
    'cur_state': ('cur_state',),
    'ref_state': ('ref_state',),
    'lt':        ('low_thrust_flag',),
    'ht':        ('high_thrust_flag',),
    'hr':        ('body_rates_flag', 'nody_rates_flag'),
    'comp_time': ('comput_time',),
    'b_rates':   ('b_rates_out', 'body_rates_out'),
    'thrust':    ('thrust_out',),
}

# only some loggers write these
OPTIONAL_LOG_KEYS = {
    'timestamp': ('timestamp',),
}

def load_datasets(filepaths, config_dict):
    """Load each logged run into a dict of tensors, applying its 'cut' and 'shift'."""
    datasets = {}

    for filepath in filepaths:
        expanded_path = os.path.expanduser(filepath)
        full_path = expanded_path if os.path.dirname(expanded_path) else os.path.join(DATA_FOLDER, expanded_path)

        if not os.path.exists(full_path):
            print(f"Warning: {full_path} not found! Skipping...")
            continue

        module = torch.jit.load(full_path)
        logged = {name: param for name, param in module.named_parameters(recurse=False)}
        logged.update({name: buffer for name, buffer in module.named_buffers(recurse=False)})

        tensors = {}
        for key, aliases in LOG_KEYS.items():
            name = next((alias for alias in aliases if alias in logged), None)
            if name is None:
                raise KeyError(f"\n[!] '{full_path}' has no {' / '.join(aliases)}. Available keys: {list(logged.keys())}")
            tensors[key] = logged[name]
        for key, aliases in OPTIONAL_LOG_KEYS.items():
            name = next((alias for alias in aliases if alias in logged), None)
            if name is not None:
                tensors[key] = logged[name]

        ds_config = config_dict.get(filepath, {})
        cut_steps = ds_config.get("cut", 0)
        if cut_steps > 0:
            tensors = {key: tensor[cut_steps:] for key, tensor in tensors.items()}

        # cloned because the shift below is applied in place
        tensors['cur_state'] = tensors['cur_state'].clone()
        tensors['ref_state'] = tensors['ref_state'].clone()

        shift_vals = ds_config.get("shift", [0.0, 0.0, 0.0])
        if any(v != 0.0 for v in shift_vals):
            cur = tensors['cur_state']
            shift_tensor = torch.tensor(shift_vals, device=cur.device, dtype=cur.dtype)
            tensors['cur_state'][:, IDX.POS] += shift_tensor
            tensors['ref_state'][:, IDX.POS] += shift_tensor

        datasets[filepath] = tensors

    if not datasets: raise FileNotFoundError("No valid dataset files found!")
    return datasets

def load_reference_csv(path):
    """Positions and velocities of the flown trajectory, one row per CSV_DT (csv_tracker column layout)."""
    full_path = os.path.expanduser(path)
    if not os.path.exists(full_path):
        raise FileNotFoundError(f"Reference trajectory {full_path} not found - set REFERENCE_CSV to the CSV the runs flew")
    rows = np.loadtxt(full_path, delimiter=",", usecols=range(6))
    return rows[:, 0:3], rows[:, 3:6]

def get_core_name(filepath):
    # Try to load custom legend name from configuration
    config = DATASET_CONFIG.get(filepath, {})
    if "legend_name" in config:
        return config["legend_name"]

    parts = os.path.basename(filepath).split('_')
    if len(parts) > 2:
        return "NMPC" if parts[2].lower() == "nmpc" else parts[2]
    return os.path.basename(filepath)

# ==============================================================================
# MATH HELPERS
# ==============================================================================
def window_span(mode):
    """The window on the trajectory clock [s]; 0 is the moment the reference leaves its start."""
    if mode == "moving":
        return 0.0, T_END
    return -HOVER_PAD_START_S, T_END + HOVER_PAD_END_S

def get_window_bounds(t, mode=STATS_WINDOW):
    """Sample range [start, end) of the window, picked by time so every run covers the same span."""
    if mode == "full":
        return 0, len(t)
    lo, hi = window_span(mode)
    return int(np.searchsorted(t, lo, side='left')), int(np.searchsorted(t, hi, side='right'))

def format_ranges(indices):
    if len(indices) == 0: return "none"
    ranges, start, prev = [], indices[0], indices[0]
    for idx in indices[1:]:
        if idx == prev + 1: prev = idx
        else:
            ranges.append(str(start) if start == prev else f"{start}-{prev}")
            start = prev = idx
    ranges.append(str(start) if start == prev else f"{start}-{prev}")
    return ", ".join(ranges)

def rotate_2d(x_arr, y_arr, pivot_x, pivot_y, angle_deg):
    if angle_deg == 0.0: return x_arr, y_arr
    angle_rad = math.radians(angle_deg)
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    x_shifted, y_shifted = x_arr - pivot_x, y_arr - pivot_y
    return x_shifted * c - y_shifted * s + pivot_x, x_shifted * s + y_shifted * c + pivot_y

def closest_on_polyline(point, path_pts, lo, hi):
    """Closest point to `point` on the polyline through path_pts[lo..hi] -> (fractional row, distance, that point)."""
    lo = min(lo, len(path_pts) - 2)
    hi = max(hi, lo + 1)
    p1 = path_pts[lo:hi]
    seg = path_pts[lo + 1:hi + 1] - p1
    rel = point - p1
    t = np.clip(np.einsum('ij,ij->i', rel, seg) / np.maximum(np.einsum('ij,ij->i', seg, seg), 1e-18), 0.0, 1.0)
    dist = np.linalg.norm(rel - t[:, None] * seg, axis=1)
    j = int(np.argmin(dist))
    return lo + j + t[j], float(dist[j]), p1[j] + t[j] * seg[j]

def follow_reference(ref_pos, ref_vel, csv_pos, csv_vel, rows_per_step=4, max_reach_s=5.0):
    """The fractional CSV row every logged ref_state sits on; NaN where it is not on the trajectory.

    Walked in log order and only searched just ahead of the previous match, so where the
    trajectory crosses or comes back to itself a sample cannot snap onto the other pass.
    """
    frac = np.full(len(ref_pos), np.nan)
    last = len(csv_pos) - 1
    last_row, last_k = 0.0, -1
    for k in range(len(ref_pos)):
        reach = min(int(max_reach_s / CSV_DT), rows_per_step * (k - last_k))
        lo, hi = max(0, int(last_row) - 1), min(last, int(last_row) + 2 + reach)
        row, dist, _ = closest_on_polyline(ref_pos[k], csv_pos, lo, hi)
        j = min(int(row), last - 1)
        vel = csv_vel[j] + (row - j) * (csv_vel[j + 1] - csv_vel[j])
        if dist < CLOCK_MATCH_TOL and np.linalg.norm(ref_vel[k] - vel) < CLOCK_VEL_TOL:
            frac[k], last_row, last_k = row, row, k
    return frac

def trajectory_clock(ref_pos, ref_vel, csv_pos, csv_vel, timestamp=None):
    """Time [s] of every logged sample on the trajectory's own clock, 0 when the reference leaves its start.

    Read off the CSV row the logged reference was at, which needs no assumption about the
    control rate, and is the same clock for every run. A log with its own timestamps keeps
    them; only their zero is moved onto the trajectory start.
    """
    frac = follow_reference(ref_pos, ref_vel, csv_pos, csv_vel)
    csv_speed = np.linalg.norm(csv_vel, axis=1)
    trusted = ~np.isnan(frac)
    trusted[trusted] = np.interp(frac[trusted], np.arange(len(csv_pos)), csv_speed) >= CLOCK_MIN_SPEED
    k = np.flatnonzero(trusted)
    if len(k) < 2:
        raise ValueError("the logged ref_state never follows the reference CSV - wrong REFERENCE_CSV or 'shift'?")
    tau = np.maximum.accumulate(frac[k]) * CSV_DT

    if timestamp is not None:
        return timestamp - np.median(timestamp[k] - tau)

    # The controller resamples the tracker's horizon at its own ros::Time::now() every step, so
    # tau is exact wherever the reference moves; samples it could not place are bridged linearly.
    steps = np.arange(len(ref_pos))
    t = np.interp(steps, k, tau)
    a, b = k[0], k[-1]

    # the hover before and after the trajectory has no clock: carry on at the rate next to it
    n_edge = max(2, min(CLOCK_EDGE_STEPS, b - a + 1))
    dt_start = (t[a + n_edge - 1] - t[a]) / (n_edge - 1)
    dt_end = (t[b] - t[b - n_edge + 1]) / (n_edge - 1)
    t[:a] = t[a] - (a - steps[:a]) * dt_start
    t[b + 1:] = t[b] + (steps[b + 1:] - b) * dt_end
    return t

def distance_to_path(points, t, path_pts, span_s=PATH_SEARCH_SPAN_S):
    """Distance from every sample to the reference path, and the offset vector from the path to it.

    Starts at the CSV row the reference was at for that sample and slides along the path,
    whichever way gets closer, until the distance stops shrinking. Being early or late costs
    nothing, but the match cannot jump across to a separate pass of the trajectory (a hairpin
    leg, a crossing) the way a plain nearest-point search does.
    """
    last = len(path_pts) - 1
    span = int(span_s / CSV_DT)
    rows = np.clip(np.rint(t / CSV_DT), 0, last).astype(int)
    dist, offset = np.empty(len(points)), np.empty_like(points)

    for k, (point, row) in enumerate(zip(points, rows)):
        lo, hi = max(0, row - span), min(last, row + span)
        d = np.linalg.norm(path_pts[lo:hi + 1] - point, axis=1)
        i = row - lo
        # first local minimum reached going forward / backward from the reference row
        fwd = i + int(np.argmax(np.append(np.diff(d[i:]) >= 0, True)))
        bwd = i - int(np.argmax(np.append(np.diff(d[:i + 1])[::-1] <= 0, True)))
        best = lo + (fwd if d[fwd] <= d[bwd] else bwd)
        _, dist[k], foot = closest_on_polyline(point, path_pts, max(0, best - 1), min(last, best + 1))
        offset[k] = point - foot
    return dist, offset

def index_at(t_query, t):
    """Fractional sample index of each t_query on the timeline t; NaN outside it."""
    return np.interp(t_query, t, np.arange(len(t)), left=np.nan, right=np.nan)

def time_weights(t):
    """How long each sample stands for; sum(w * y) is the trapezoid integral of y over t."""
    w = np.zeros(len(t))
    if len(t) > 1:
        dt = np.diff(t)
        w[:-1] += dt / 2
        w[1:] += dt / 2
    return w

def weighted_percentile(a, w, q):
    order = np.argsort(a)
    a, cw = a[order], np.cumsum(w[order]) - w[order] / 2
    return float(np.interp(q / 100.0, cw / cw[-1] if cw[-1] > 0 else cw, a))

def weighted_mean(a, w):
    """Time-weighted mean, NaN samples skipped."""
    a = np.asarray(a, dtype=float)
    ok = ~np.isnan(a)
    return float(np.average(a[ok], weights=w[ok])) if np.any(ok) and w[ok].sum() > 0 else float('nan')

def interp_series(frac_idx, values):
    """Resample values at fractional indices; NaN outside the source range. Handles (N,) and (N, k)."""
    src_idx = np.arange(len(values))
    if values.ndim == 1:
        return np.interp(frac_idx, src_idx, values, left=np.nan, right=np.nan)
    return np.column_stack([np.interp(frac_idx, src_idx, values[:, j], left=np.nan, right=np.nan)
                            for j in range(values.shape[1])])

def wrap_angle(a):
    """Into [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi

def unwrap_nan(a):
    """np.unwrap down the columns, skipping NaN samples (np.unwrap would turn everything after one into NaN)."""
    out = np.full_like(a, np.nan)
    for j in range(a.shape[1]):
        ok = ~np.isnan(a[:, j])
        out[ok, j] = np.unwrap(a[ok, j])
    return out

def to_rotations(q_log, fmt=QUAT_FORMAT):
    """The logged (N, 4) quaternions as one scipy Rotation, and which of them are usable.

    A few logged reference quaternions are not unit norm, e.g. [0.707, 0, 0, 0]: what Eigen makes
    of the tracker's degenerate attitude for the first CSV row (zero velocity, so no heading).
    scipy would silently normalise them into a bogus attitude, so they are flagged instead.
    """
    q = np.asarray(q_log, dtype=float)
    if fmt.lower() == 'wxyz':
        q = q[:, [1, 2, 3, 0]]
    ok = np.abs(np.linalg.norm(q, axis=1) - 1.0) <= 1e-3
    q = q.copy()
    q[~ok] = [0.0, 0.0, 0.0, 1.0]
    return R.from_quat(q), ok

def euler_rpy(rot, ok):
    """Roll, pitch, yaw [rad] (yaw-pitch-roll, i.e. intrinsic Z-Y-X); NaN where the quaternion was unusable."""
    rpy = rot.as_euler('ZYX')[:, ::-1].copy()
    rpy[~ok] = np.nan
    return rpy

def attitude_errors(rot_cur, rot_ref, yaw_cur, yaw_ref, ok):
    """Total, heading and tilt error [rad] between the actual and the reference attitude.

    total    full rotation angle between the two attitudes
    heading  yaw difference, the same yaw as the Euler plot (azimuth of the projected body x axis)
    tilt     angle between the body z axes (thrust directions); heading plays no part in it
    """
    total = (rot_ref.inv() * rot_cur).magnitude()
    z_cur, z_ref = rot_cur.apply([0, 0, 1]), rot_ref.apply([0, 0, 1])
    tilt = np.arctan2(np.linalg.norm(np.cross(z_cur, z_ref), axis=1), np.sum(z_cur * z_ref, axis=1))
    heading = np.abs(wrap_angle(yaw_cur - yaw_ref))
    total[~ok], tilt[~ok], heading[~ok] = np.nan, np.nan, np.nan
    return total, heading, tilt

def moving_median(data, window):
    if window % 2 == 0: window += 1
    pad, n, result = window // 2, len(data), np.zeros_like(data)
    for i in range(n):
        chunk = data[max(0, i - pad):min(n, i + pad + 1)]
        # nanmedian: dropped samples (invalid ref quaternions) must not punch holes in the curve
        result[i] = np.nanmedian(chunk) if np.any(~np.isnan(chunk)) else np.nan
    return result

def smooth(values, window):
    """Median filter, column-wise for 2-D input. window=None leaves the data untouched."""
    if window is None: return values
    if values.ndim == 1: return moving_median(values, window)
    return np.column_stack([moving_median(values[:, j], window) for j in range(values.shape[1])])

def nan_safe_auc(y, x):
    finite = ~np.isnan(y)
    if np.count_nonzero(finite) < 2: return float('nan')
    return np.trapezoid(y[finite], x=x[finite])

def get_robust_ylim(data_list, pct=99.5, margin=0.25):
    all_data = np.concatenate([d[~np.isnan(d)] for d in data_list if len(d[~np.isnan(d)]) > 0])
    if len(all_data) == 0: return None
    max_normal = max(1e-4, np.percentile(np.abs(all_data), pct))
    return -max_normal * (1.0 + margin), max_normal * (1.0 + margin)

# ==============================================================================
# PER-RUN EXTRACTION
# ==============================================================================
def extract_run(name, tensors):
    """Everything derived from one logged run, on its own timeline.

    Errors are taken against the ref_state that this controller actually tracked,
    in the raw frame: 'shift' cancels in the difference and the optional yaw
    rotation below only spins x/y, which preserves the error norms. The time of
    each sample and the path error come from the reference CSV, shifted the same way.
    """
    cur, ref = tensors['cur_state'], tensors['ref_state']

    cur_pos, ref_pos = cur[:, IDX.POS].cpu().numpy(), ref[:, IDX.POS].cpu().numpy()
    pos_err_vec = cur_pos - ref_pos

    csv_pos = REF_CSV_POS + np.asarray(DATASET_CONFIG[name].get("shift", [0.0, 0.0, 0.0]))
    timestamp = tensors['timestamp'].cpu().numpy() if 'timestamp' in tensors else None
    t = trajectory_clock(ref_pos, ref[:, IDX.VEL].cpu().numpy(), csv_pos, REF_CSV_VEL, timestamp)
    path_dist, path_off = distance_to_path(cur_pos, t, csv_pos)

    vel_err = torch.norm(cur[:, IDX.VEL] - ref[:, IDX.VEL], dim=1).cpu().numpy()
    ome_err = torch.norm(cur[:, IDX.OME] - ref[:, IDX.OME], dim=1).cpu().numpy()

    rot_cur, ok_cur = to_rotations(cur[:, IDX.ATT].cpu().numpy())
    rot_ref, ok_ref = to_rotations(ref[:, IDX.ATT].cpu().numpy())
    cur_euler, ref_euler = euler_rpy(rot_cur, ok_cur), euler_rpy(rot_ref, ok_ref)
    att = np.column_stack(attitude_errors(rot_cur, rot_ref, cur_euler[:, 2], ref_euler[:, 2], ok_cur & ok_ref))

    lt = tensors['lt'].cpu().numpy().astype(bool)
    ht = tensors['ht'].cpu().numpy().astype(bool)
    hr = tensors['hr'].cpu().numpy().astype(bool)
    thrust = tensors['thrust'].cpu().numpy()
    b_rates = tensors['b_rates'].cpu().numpy()

    x, y, z = cur_pos[:, 0], cur_pos[:, 1], cur_pos[:, 2]
    ref_x, ref_y, ref_z = ref_pos[:, 0], ref_pos[:, 1], ref_pos[:, 2]

    lo, hi = window_span("moving")
    moving = (t >= lo) & (t <= hi)
    lo, hi = window_span("padded")
    moving_padded = (t >= lo) & (t <= hi)

    rot_deg = DATASET_CONFIG[name].get("rotate_z_deg", 0.0)
    if rot_deg != 0.0 and np.any(moving_padded):
        pivot_idx = np.where(moving_padded)[0][0]
        p_x, p_y = x[pivot_idx], y[pivot_idx]
        x, y = rotate_2d(x, y, p_x, p_y, rot_deg)
        ref_x, ref_y = rotate_2d(ref_x, ref_y, p_x, p_y, rot_deg)

    # unit heading vectors for the trajectory arrows
    u, v, w = np.gradient(x), np.gradient(y), np.gradient(z)
    norm = np.sqrt(u**2 + v**2 + w**2) + 1e-8

    return {
        'name': name, 'core': get_core_name(name),
        'x': x, 'y': y, 'z': z,
        'ref_x': ref_x, 'ref_y': ref_y, 'ref_z': ref_z,
        'cur_pts': np.column_stack((x, y, z)),
        'ref_pts': np.column_stack((ref_x, ref_y, ref_z)),
        'u': u / norm, 'v': v / norm, 'w': w / norm,
        't': t, 'clock': "log timestamps" if timestamp is not None else "reference CSV",
        'moving': moving, 'moving_padded': moving_padded,

        'pos_err_vec': pos_err_vec,
        'err_to_ref': np.linalg.norm(pos_err_vec, axis=1),
        'path_dist': path_dist, 'path_off': path_off,
        'vel_err': vel_err, 'ome_err': ome_err,
        'att_err': att[:, 0], 'head_err': att[:, 1], 'tilt_err': att[:, 2],
        # continuous (unwrapped) so they resample cleanly onto another timeline; wrapped again for display
        'cur_euler': unwrap_nan(cur_euler), 'ref_euler': unwrap_nan(ref_euler),
        'ref_vel_vec': ref[:, IDX.VEL].cpu().numpy(),
        'ref_ome_mag': torch.norm(ref[:, IDX.OME], dim=1).cpu().numpy(),

        'lt': lt, 'ht': ht, 'hr': hr,
        'lt_idx': np.where(lt)[0], 'ht_idx': np.where(ht)[0], 'hr_idx': np.where(hr)[0],
        'comp_time': tensors['comp_time'].cpu().numpy(),
        # per second, on the real time between samples
        'thrust': thrust, 'thrust_diff': np.gradient(thrust, t),
        'b_rates': b_rates, 'b_rates_diff': np.gradient(b_rates, t, axis=0),
    }

def error_to_master(run, master):
    """Distance from each sample of run to where the master was at the same moment of the trajectory.

    Both clocks are read off the same reference, so the same time is the same point of the
    reference path - also where the trajectory crosses itself. NaN outside the master's log.
    """
    master_at = interp_series(index_at(run['t'], master['t']), master['cur_pts'])
    return np.linalg.norm(run['cur_pts'] - master_at, axis=1)

def trace_color(i):
    """The master is always blue; every approximation takes the next palette colour."""
    return 'blue' if i == 0 else COLORS_2D[(i - 1) % len(COLORS_2D)]

def apply_hover_mask(arr, mask):
    arr_masked = np.array(arr, dtype=float).copy()
    arr_masked[~mask] = np.nan
    return arr_masked

# ==============================================================================
# EXTRACT MASTER & APPROXIMATIONS
# ==============================================================================
datasets = load_datasets(file_list, DATASET_CONFIG)
REF_CSV_POS, REF_CSV_VEL = load_reference_csv(REFERENCE_CSV)
T_END = (len(REF_CSV_POS) - 1) * CSV_DT      # trajectory end on the clock [s]
print(f"Datasets loaded... reference trajectory: {len(REF_CSV_POS)} rows, {T_END:.2f} s")

runs = [extract_run(name, tensors) for name, tensors in datasets.items()]
master, approximations = runs[0], runs[1:]
master_core = master['core']

for run in approximations:
    run['err_to_master'] = error_to_master(run, master)

# ==============================================================================
# HOVER / NON-MOVING INDICES PRINT
# ==============================================================================
print("\n=== Hover / Non-Moving Indices ===")
for run in runs:
    hover_idx = np.where(~run['moving'])[0]
    print(f"{run['name']} (len={len(run['moving'])}) -> idxs: {format_ranges(hover_idx)} are non moving")
print("==================================\n")

# ==============================================================================
# 3D PLOTTING (Plotly)
# ==============================================================================
def plot_violations_3d(fig, run):
    for key, color, _ in VIOLATIONS:
        idx = run[key]
        valid = idx[run['moving_padded'][idx]] if len(idx) > 0 else []
        if len(valid) > 0:
            fig.add_trace(go.Scatter3d(x=run['x'][valid], y=run['y'][valid], z=run['z'][valid], mode='markers',
                marker=dict(symbol='square', size=MARKER_SIZE_3D, color=color, line=dict(color='black', width=1)), showlegend=False, hoverinfo='skip'))

fig = go.Figure()

fig.add_trace(go.Scatter3d(
    x=apply_hover_mask(master['ref_x'], master['moving_padded']), y=apply_hover_mask(master['ref_y'], master['moving_padded']), z=apply_hover_mask(master['ref_z'], master['moving_padded']),
    mode='lines', line=dict(color='rgba(102,255,0,1)', width=2, dash='solid'), name='Reference Trajectory'
))

for i, run in enumerate(runs):
    color, core = trace_color(i), run['core']
    mask = run['moving_padded']
    colorbar_x_pos = 1.0 if i == 0 else 1.2 + ((i - 1) * 0.2)

    fig.add_trace(go.Scatter3d(
        x=apply_hover_mask(run['x'], mask), y=apply_hover_mask(run['y'], mask), z=apply_hover_mask(run['z'], mask),
        mode='lines',
        line=dict(
            color=apply_hover_mask(run['err_to_ref'], mask),
            colorscale="Inferno", width=4, showscale=True, cmin=0, cmax=MAX_ERROR_THRESHOLD,
            colorbar=dict(title=f"Err: {core} to Ref", x=colorbar_x_pos, thickness=15)
        ), showlegend=False, name=f'{core}'
    ))
    fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode='lines', line=dict(color=color, width=4), showlegend=True, name=f'{core}'))

    idx_3d = np.arange(0, len(run['x']), ARROW_INTERVAL_3D)
    idx_3d = idx_3d[mask[idx_3d]]
    if len(idx_3d) > 0:
        fig.add_trace(go.Cone(
            x=run['x'][idx_3d], y=run['y'][idx_3d], z=run['z'][idx_3d], u=run['u'][idx_3d], v=run['v'][idx_3d], w=run['w'][idx_3d],
            sizemode="raw", sizeref=ARROW_SIZE_3D, anchor="tail", colorscale=[[0, color], [1, color]], showscale=False, hoverinfo='skip', showlegend=False
        ))

    plot_violations_3d(fig, run)

for _, flag_color, flag_name in VIOLATIONS:
    fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode='markers',
        marker=dict(symbol='square', size=MARKER_SIZE_3D, color=flag_color, line=dict(color='black', width=1)), showlegend=True, name=flag_name))

axis_styling = dict(showbackground=True, backgroundcolor="rgba(0, 0, 0, 0.3)", gridcolor="black", gridwidth=2, zerolinecolor="black", zerolinewidth=2, showspikes=True, spikethickness=1, spikecolor='gray')
fig.update_layout(
    title=f"Trajectory Tracking Error to Reference (Clamped at {MAX_ERROR_THRESHOLD}m)",
    scene=dict(xaxis_title='X (m)', yaxis_title='Y (m)', zaxis_title='Z (m)', xaxis=axis_styling, yaxis=axis_styling, zaxis=axis_styling, aspectmode='data'),
    width=1800, height=800,
    legend=dict(x=0.02, y=0.98, bgcolor="rgba(255, 255, 255, 0.8)", bordercolor="gray", borderwidth=1, itemsizing='constant')
)
fig.write_html("trajectory_comparison.html", auto_open=False, include_plotlyjs='cdn')

# ==============================================================================
# 2D PLOTTING (Matplotlib)
# ==============================================================================
def plot_violations_2d(run):
    for key, color, _ in VIOLATIONS:
        idx = run[key]
        valid = idx[run['moving_padded'][idx]] if len(idx) > 0 else []
        if len(valid) > 0: plt.scatter(run['x'][valid], run['y'][valid], c=color, marker='s', s=MARKER_SIZE_2D, edgecolors='black', zorder=5)

print("Generating 2D top-down vector graphic...")
plt.figure(figsize=(10, 8))

plt.plot(apply_hover_mask(master['ref_x'], master['moving_padded']), apply_hover_mask(master['ref_y'], master['moving_padded']), label='Reference', color='gray', linestyle='--', linewidth=2)

for i, run in enumerate(runs):
    color, mask = trace_color(i), run['moving_padded']

    # the master is drawn slightly heavier than the approximations laid over it
    plt.plot(apply_hover_mask(run['x'], mask), apply_hover_mask(run['y'], mask), label=f"{run['core']}", color=color,
             linewidth=2 if i == 0 else 1.5, alpha=None if i == 0 else 0.8)

    idx_2d = np.arange(0, len(run['x']), ARROW_INTERVAL_2D)
    idx_2d = idx_2d[mask[idx_2d]]
    if len(idx_2d) > 0:
        plt.quiver(run['x'][idx_2d], run['y'][idx_2d], run['u'][idx_2d], run['v'][idx_2d], color=color, scale=ARROW_SCALE_2D, alpha=0.8, width=0.004, pivot='tail')

    plot_violations_2d(run)

for _, flag_color, flag_name in VIOLATIONS:
    plt.scatter([], [], c=flag_color, marker='s', s=MARKER_SIZE_2D, edgecolors='black', label=flag_name)

plt.title('Top-Down Trajectory View (X-Y Plane)', fontsize=14)
plt.xlabel('X Position (m)', fontsize=12)
plt.ylabel('Y Position (m)', fontsize=12)
plt.axis('equal'); plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(loc='upper left', bbox_to_anchor=(1.02, 1))

plt.savefig("top_down_trajectories.svg", format='svg', bbox_inches='tight')
print(f"Saved 2D plot as top_down_trajectories.svg")

# ==============================================================================
# ALIGN APPROXIMATIONS ONTO THE MASTER TIMELINE (for the time-axis plots only)
# ==============================================================================
print("Generating aligned performance and smoothness metrics...")

# series that get resampled onto the master timeline; keys match the run dicts
ALIGNED_KEYS = ['comp_time', 'thrust_diff', 'b_rates_diff', 'err_to_master', 'err_to_ref',
                'vel_err', 'ome_err', 'att_err', 'head_err', 'tilt_err', 'cur_euler']

m_start_move, m_end_move = get_window_bounds(master['t'], mode="padded")
t_x_axis = master['t'][m_start_move:m_end_move]     # trajectory time [s], shared by every run

aligned_approx = []
for run in approximations:
    aligned = {key: interp_series(index_at(t_x_axis, run['t']), run[key]) for key in ALIGNED_KEYS}
    aligned['core'] = run['core']
    aligned_approx.append(aligned)

# ==============================================================================
# PERFORMANCE METRICS PLOTTING
# ==============================================================================
def curves(key, window=None, include_master=True):
    """Yield (label, colour, t, values) for the master and every approximation.

    Series are already cut to the plotting window, stripped of the NaNs the
    alignment leaves outside a run's own span, and median filtered if asked.
    """
    if include_master:
        yield master_core, trace_color(0), t_x_axis, smooth(master[key][m_start_move:m_end_move], window)

    for i, aligned in enumerate(aligned_approx, start=1):
        values = aligned[key]
        valid = ~np.isnan(values if values.ndim == 1 else values[:, 0])
        if np.any(valid):
            yield aligned['core'], trace_color(i), t_x_axis[valid], smooth(values[valid], window)

def plot_error_metric(key, ylabel, title, filename, include_master=True):
    plt.figure(figsize=(10, 4))
    for label, color, t, err in curves(key, ERROR_MEDIAN_WINDOW if SMOOTH_ERROR else None, include_master):
        plt.plot(t, err, label=f'{label} (AUC: {nan_safe_auc(err, t):.2f})', color=color, linewidth=1.5, alpha=0.9)

    plt.title(title)
    plt.xlabel('Time (s)')
    plt.ylabel(ylabel)
    plt.legend(loc='best')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.savefig(filename, format='svg', bbox_inches='tight')
    plt.close()

# GRAPH: Euler Angles Tracking
def plot_angle(ax, t, angle, **kwargs):
    """An angle wrapped to [-pi, pi], the line broken where it wraps instead of drawn across the plot."""
    a = wrap_angle(angle)
    cut = np.flatnonzero(np.abs(np.diff(a)) > np.pi) + 1
    ax.plot(np.insert(t, cut, np.nan), np.insert(a, cut, np.nan), **kwargs)

fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
labels = ['Roll (rad)', 'Pitch (rad)', 'Yaw (rad)']

for j in range(3):
    plot_angle(axs[j], t_x_axis, master['ref_euler'][m_start_move:m_end_move, j], label='Reference' if j==0 else "", color='black', linestyle='--', linewidth=1.5, alpha=0.8)
    plot_angle(axs[j], t_x_axis, master['cur_euler'][m_start_move:m_end_move, j], label=master_core if j==0 else "", color='blue', linewidth=1.5, alpha=0.8)

for label, color, t, euler in curves('cur_euler', include_master=False):
    for j in range(3):
        plot_angle(axs[j], t, euler[:, j], label=label if j==0 else "", color=color, linewidth=1.0, alpha=0.8)

for j in range(3):
    axs[j].set_ylabel(labels[j])
    if j == 1:      # Z-Y-X pitch only spans [-pi/2, pi/2]
        axs[j].set_yticks([-np.pi / 2, -np.pi / 4, 0, np.pi / 4, np.pi / 2], ['-π/2', '-π/4', '0', 'π/4', 'π/2'])
    else:
        axs[j].set_yticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], ['-π', '-π/2', '0', 'π/2', 'π'])
    axs[j].grid(True, linestyle=':', alpha=0.7)

axs[2].set_xlabel("Time (s)")
fig.legend(loc='upper right', bbox_to_anchor=(0.98, 0.98))
plt.tight_layout()
axs[0].set_title("Euler Angles Tracking (Actual vs Reference)")
plt.savefig("tracking_euler_angles.svg", format='svg', bbox_inches='tight')
plt.close()

# GRAPH 1: Computation Time
plt.figure(figsize=(10, 4))
for label, color, t, comp in curves('comp_time', COMP_MEDIAN_WINDOW):
    plt.plot(t, comp, label=label, color=color, linewidth=1.5, alpha=0.9)

plt.title(f'Computation Time (Median Filtered, Window={COMP_MEDIAN_WINDOW})'); plt.xlabel('Time (s)'); plt.ylabel('Computation time (μs)'); plt.legend(loc='best'); plt.grid(True, linestyle=':', alpha=0.7)
plt.savefig("computation_time.svg", format='svg', bbox_inches='tight')

# GRAPH 2: Tracking errors
ERROR_SUFFIX = f" (Median Filtered, Window={ERROR_MEDIAN_WINDOW})" if SMOOTH_ERROR else ""

plot_error_metric('err_to_master', 'Error (m)', f'Approximation Tracking Error Relative to {master_core}{ERROR_SUFFIX}',
                  'tracking_error_to_master.svg', include_master=False)
plot_error_metric('err_to_ref', 'Error (m)', f'Tracking Path Error Relative to True Reference{ERROR_SUFFIX}',
                  'tracking_error_to_ref.svg')
plot_error_metric('vel_err', 'Velocity Error (m/s)', f'Velocity Error Relative to True Reference{ERROR_SUFFIX}',
                  'tracking_error_velocity.svg')
plot_error_metric('ome_err', 'Body Rates Error (rad/s)', f'Body Rates Error Relative to True Reference{ERROR_SUFFIX}',
                  'tracking_error_body_rates.svg')
plot_error_metric('att_err', 'Attitude Error (rad)', f'Total Attitude Error Relative to True Reference{ERROR_SUFFIX}',
                  'tracking_error_attitude.svg')
plot_error_metric('head_err', 'Heading Error (rad)', f'Heading (Yaw) Error Relative to True Reference{ERROR_SUFFIX}',
                  'tracking_error_heading.svg')
plot_error_metric('tilt_err', 'Tilt Error (rad)', f'Attitude Error without Heading (Tilt Error){ERROR_SUFFIX}',
                  'tracking_error_tilt.svg')

# GRAPH 3: Thrust Smoothness
plt.figure(figsize=(10, 4))
all_thrust_data = []
for label, color, t, thr in curves('thrust_diff', THRUST_MEDIAN_WINDOW if SMOOTH_THRUST else None):
    plt.plot(t, thr, label=label, color=color, linewidth=1.0, alpha=0.8)
    all_thrust_data.append(thr)

title_thr = 'Thrust Output Smoothness'
plt.xlabel('Time (s)'); plt.ylabel('d(Thrust) / dt [1/s]'); plt.legend(loc='upper right', bbox_to_anchor=(0.99, 0.99)); plt.grid(True, linestyle=':', alpha=0.7)
plt.title(title_thr); plt.savefig("thrust_smoothness_full.svg", format='svg', bbox_inches='tight')

ylims = get_robust_ylim(all_thrust_data)
if ylims: plt.ylim(ylims)
plt.title(title_thr + ' (Zoomed / Outliers Ignored)'); plt.savefig("thrust_smoothness_zoomed.svg", format='svg', bbox_inches='tight'); plt.close()

# GRAPH 4: Body Rates Smoothness
fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
labels, all_brates_data = ['Roll', 'Pitch', 'Yaw'], [[], [], []]

for label, color, t, b_rates in curves('b_rates_diff', BRATES_MEDIAN_WINDOW if SMOOTH_BRATES else None):
    for j in range(3):
        axs[j].plot(t, b_rates[:, j], label=label if j==0 else "", color=color, linewidth=1.0, alpha=0.8)
        all_brates_data[j].append(b_rates[:, j])

for j in range(3): axs[j].set_ylabel(f"d({labels[j]} rate) / dt [rad/s²]"); axs[j].grid(True, linestyle=':', alpha=0.7)
axs[2].set_xlabel("Time (s)"); fig.legend(loc='upper right', bbox_to_anchor=(0.98, 0.98)); plt.tight_layout()

title_br = "Body Rates Output Smoothness"
axs[0].set_title(title_br); plt.savefig("body_rates_smoothness_full.svg", format='svg', bbox_inches='tight')
axs[0].set_title(title_br + " (Zoomed / Outliers Ignored)")
for j in range(3):
    ylims = get_robust_ylim(all_brates_data[j])
    if ylims: axs[j].set_ylim(ylims)
plt.savefig("body_rates_smoothness_zoomed.svg", format='svg', bbox_inches='tight'); plt.close()

# ==============================================================================
# SAVE STATS
# ==============================================================================
# Every metric below is computed on each dataset's OWN timeline against the
# ref_state its controller was actually tracking at that step (the path adherence
# rows against the reference CSV). No cross-dataset interpolation is involved -
# that is only used for plotting.
#
# Each sample is weighted by the time it stands for, read off the trajectory clock:
# the logging rate differs between runs and even drifts within one, so a plain
# per-sample mean over-weights whichever stretch happened to be logged faster.
# AUC = sum(w * error) is the trapezoid integral over that real time.
print("Saving statistics...")

def series_stats(arr, w):
    a = np.asarray(arr, dtype=float)
    ok = ~np.isnan(a)
    a, w = a[ok], w[ok]
    if len(a) == 0 or w.sum() <= 0: return None
    mean = float(np.average(a, weights=w))
    return {
        'n': len(a),
        'mean': mean,
        'median': weighted_percentile(a, w, 50),
        'rms': float(np.sqrt(np.average(a**2, weights=w))),
        'std': float(np.sqrt(np.average((a - mean)**2, weights=w))),
        'max': float(np.max(a)),
        'p95': weighted_percentile(a, w, 95),
        'p99': weighted_percentile(a, w, 99),
        'auc': float(np.sum(w * a)),
    }

def threshold_stats(arr, thr, w):
    """Steps above thr, the time they cover, the time with data, and the longest stretch above it [s]."""
    a = np.asarray(arr, dtype=float)
    ok = ~np.isnan(a)
    over = ok & (a > thr)
    longest = run = 0.0
    for flag, wk in zip(over, w):
        run = run + wk if flag else 0.0
        longest = max(longest, run)
    return int(np.count_nonzero(over)), float(w[over].sum()), float(w[ok].sum()), longest

def decompose_track_error(pos_err, ref_vel, min_speed=TRACK_FRAME_MIN_SPEED):
    """Split the position error into a path frame built from the reference velocity.
       along   (+) ahead of the reference / (-) lagging behind it
       lateral (+) left of the reference path (horizontal, perpendicular to it)
       vert    (+) above the reference path
       Samples slower than min_speed have no defined path direction -> NaN."""
    n = len(pos_err)
    along, lateral, vert = (np.full(n, np.nan) for _ in range(3))

    speed = np.linalg.norm(ref_vel, axis=1)
    tang = np.zeros_like(ref_vel)
    ok = speed >= min_speed
    tang[ok] = ref_vel[ok] / speed[ok, None]

    # horizontal normal; degenerate for a perfectly vertical path segment
    lat_dir = np.cross(np.array([0.0, 0.0, 1.0]), tang)
    lat_norm = np.linalg.norm(lat_dir, axis=1)
    ok &= lat_norm > 1e-6
    if not np.any(ok): return along, lateral, vert, ok

    lat_dir[ok] /= lat_norm[ok, None]
    vert_dir = np.cross(tang[ok], lat_dir[ok])

    along[ok] = np.sum(pos_err[ok] * tang[ok], axis=1)
    lateral[ok] = np.sum(pos_err[ok] * lat_dir[ok], axis=1)
    vert[ok] = np.sum(pos_err[ok] * vert_dir, axis=1)
    return along, lateral, vert, ok

STATS_HEADER = (f"  {'':<18}{'mean':>9}{'median':>9}{'RMS':>9}{'std':>9}"
                f"{'max':>9}{'p95':>9}{'p99':>9}{'AUC':>11}")

def stats_row(label, s):
    if s is None: return f"  {label:<18}(no data)"
    return (f"  {label:<18}{s['mean']:9.4f}{s['median']:9.4f}{s['rms']:9.4f}{s['std']:9.4f}"
            f"{s['max']:9.4f}{s['p95']:9.4f}{s['p99']:9.4f}{s['auc']:11.3f}")

EFFORT_HEADER = f"  {'':<26}{'mean|.|':>12}{'RMS':>12}{'max|.|':>12}"

def effort_stats(arr, w):
    a = np.asarray(arr, dtype=float)
    ok = ~np.isnan(a)
    a, w = a[ok], w[ok]
    if len(a) == 0 or w.sum() <= 0: return None
    return {'mean_abs': float(np.average(np.abs(a), weights=w)),
            'rms': float(np.sqrt(np.average(a**2, weights=w))),
            'max_abs': float(np.max(np.abs(a)))}

def effort_row(label, s):
    if s is None: return f"  {label:<26}(no data)"
    return f"  {label:<26}{s['mean_abs']:12.3f}{s['rms']:12.3f}{s['max_abs']:12.3f}"

# Metric groups on the dashboard, in the order they appear in its sidebar.
G_POS = "Position error"
G_BIAS = "Position bias"
G_EXC = "Error excursions"
G_PATH = "Path-frame split"
G_GEOM = "Path adherence (geometric)"
G_SPEED = "Error vs reference speed"
G_OTHER = "Other tracking errors"
G_VIOL = "Constraint violations"
G_EFFORT = "Control effort / smoothness"
G_COMP = "Computation time"

collector = StatsCollector(
    title=f"Controller comparison - {master_core} vs " + ", ".join(r['core'] for r in approximations)
          if approximations else f"Controller statistics - {master_core}",
    subtitle=(f"{len(runs)} run(s) - window '{STATS_WINDOW}' (hover segments excluded) - "
              f"time-weighted on the trajectory clock - every run scored against its own logged reference"),
)

win_lo, win_hi = window_span(STATS_WINDOW)
lines = []
lines.append("=" * 96)
lines.append("TRACKING & PERFORMANCE STATISTICS")
lines.append("=" * 96)
lines.append(f"Reference:    each dataset's own logged ref_state (what its controller tracked)")
lines.append(f"Path:         {os.path.basename(REFERENCE_CSV)}, every point ({len(REF_CSV_POS)} rows, {T_END:.2f} s)")
lines.append(f"Window:       '{STATS_WINDOW}'" + ("" if STATS_WINDOW == "full" else
             f"  t = {win_lo:.2f} .. {win_hi:.2f} s on the trajectory clock (0 = the reference leaves its start)"))
lines.append(f"Time base:    read off the reference CSV row each sample was tracking (or the log's own timestamps)")
lines.append(f"Statistics:   time-weighted - each sample counts for the time it covers, not 1/100 s")
lines.append(f"AUC:          integral of the error over the window [unit * s], unsmoothed raw data")
lines.append("")

for run_idx, data in enumerate(runs):
    core = data['core']
    start, end = get_window_bounds(data['t'])
    win = slice(start, end)
    n_win = end - start
    t_win = data['t'][win]
    w = time_weights(t_win)                                 # [s] the time each sample stands for
    seconds = float(t_win[-1] - t_win[0]) if n_win > 1 else 0.0
    rate = (n_win - 1) / seconds if seconds > 0 else float('nan')

    pos_err = np.asarray(data['pos_err_vec'])[win]          # signed (cur - ref) per axis
    err_3d = np.linalg.norm(pos_err, axis=1)
    err_xy = np.linalg.norm(pos_err[:, :2], axis=1)

    light, dark = DASHBOARD_COLORS[run_idx % len(DASHBOARD_COLORS)]
    collector.add_run(core, file=os.path.basename(data['name']), baseline=(run_idx == 0),
                      light=light, dark=dark, samples=n_win, seconds=seconds,
                      start=start, end=end, total=len(data['t']))

    def emit(mid, label, values, *, group, unit, row_label, better='lower', help=None, run_help=None):
        """One stats.txt row and the same numbers into the dashboard."""
        stats = series_stats(values, w)
        lines.append(stats_row(row_label, stats))
        if stats is not None:
            collector.metric(core, mid, stats, group=group, label=label, unit=unit,
                             better=better, help=help, run_help=run_help)

    lines.append("-" * 96)
    lines.append(f"{data['core']}   [{os.path.basename(data['name'])}]")
    lines.append(f"  steps {start}-{end} of {len(data['t'])}  ->  {n_win} samples, {seconds:.2f} s"
                 f"  (t = {t_win[0]:.2f} .. {t_win[-1]:.2f} s, {rate:.1f} Hz on average, clock: {data['clock']})")
    if abs(rate - 100.0) > 2.0:
        collector.note(core, f"logged at {rate:.1f} Hz on average, not 100 Hz - every statistic is weighted "
                             f"by the time each sample covers, so this does not skew them.")
    if STATS_WINDOW != "full":
        for gap, side in [(t_win[0] - win_lo, "starts"), (win_hi - t_win[-1], "ends")]:
            if gap > 0.05:
                msg = (f"the log {side} {gap:.2f} s inside the {win_lo:.2f} .. {win_hi:.2f} s window, so this run "
                       f"covers less time than the others" + (" - lower its 'cut'" if side == "starts" else ""))
                lines.append(f"  [!] {msg}")
                collector.note(core, msg + ".")
    lines.append("-" * 96)

    lines.append("Position tracking error [m]")
    lines.append(STATS_HEADER)
    emit('pos_3d', "3D position error", err_3d, group=G_POS, unit='m', row_label="3D (x,y,z)",
         help="Distance between the drone and the reference point it was tracking at that step.")
    emit('pos_xy', "Horizontal position error", err_xy, group=G_POS, unit='m', row_label="horizontal (x,y)",
         help="Position error with the altitude component removed.")
    for j, axis in enumerate(['X', 'Y', 'Z']):
        emit(f'pos_{axis.lower()}', f"{axis} error (absolute)", np.abs(pos_err[:, j]),
             group=G_POS, unit='m', row_label=f"{axis} (abs)")
    bias = np.average(pos_err, axis=0, weights=w)
    lines.append(f"  bias (signed mean)  X: {bias[0]:+.4f}   Y: {bias[1]:+.4f}   Z: {bias[2]:+.4f}")
    for j, axis in enumerate(['X', 'Y', 'Z']):
        collector.metric(core, f'bias_{axis.lower()}', bias[j], group=G_BIAS, unit='m',
                         label=f"{axis} bias", better='abs_lower',
                         help="Signed mean of (actual - reference). A non-zero bias is a steady "
                              "offset in one direction rather than symmetric noise.")
    lines.append("")

    lines.append(f"Time outside threshold (3D position error, {n_win} samples / {seconds:.2f} s in window)")
    for thr in POS_ERROR_THRESHOLDS:
        n_over, t_over, t_tot, longest = threshold_stats(err_3d, thr, w)
        pct = 100.0 * t_over / t_tot if t_tot else 0.0
        lines.append(f"  > {thr:.2f} m:{n_over:7d} steps ({pct:6.2f} % of the time)   {t_over:7.2f} s total"
                     f"   longest run {longest:6.2f} s")
        collector.metric(core, f'exc_pct_{thr}', pct, group=G_EXC, unit='%',
                         label=f"Time spent above {thr:.2f} m error",
                         help="Share of the window where the 3D position error exceeded the threshold.")
        collector.metric(core, f'exc_run_{thr}', longest, group=G_EXC, unit='s',
                         label=f"Longest single excursion above {thr:.2f} m",
                         help="Longest uninterrupted stretch above the threshold - a few long "
                              "excursions are a different failure from many short ones.")
    lines.append("")

    # Path-frame split: does the error come from lagging along the path, or from leaving it?
    ref_vel = np.asarray(data['ref_vel_vec'])[win]
    along, lateral, vert, track_ok = decompose_track_error(pos_err, ref_vel)
    cross = np.sqrt(lateral**2 + vert**2)
    track_pct = 100.0 * w[track_ok].sum() / w.sum() if w.sum() > 0 else 0.0
    lines.append(f"Path-frame error split [m]  (|v_ref| >= {TRACK_FRAME_MIN_SPEED} m/s: "
                 f"{track_pct:.1f} % of window)")
    lines.append(STATS_HEADER)
    PATH_HELP = ("The position error split in a frame built from the reference velocity, so you can "
                 "tell 'behind on the path' apart from 'off the path'. Only samples with "
                 f"|v_ref| >= {TRACK_FRAME_MIN_SPEED} m/s count - slower than that the path has no direction.")
    coverage = f"{track_pct:.1f} % of the window is fast enough to score"
    emit('track_along', "Along-track |error|", np.abs(along), group=G_PATH, unit='m',
         row_label="along-track |e|", help=PATH_HELP, run_help=coverage)
    emit('track_cross', "Cross-track |error|", cross, group=G_PATH, unit='m',
         row_label="cross-track |e|", help=PATH_HELP, run_help=coverage)
    emit('track_lateral', "Lateral |error|", np.abs(lateral), group=G_PATH, unit='m',
         row_label="lateral |e|", help=PATH_HELP, run_help=coverage)
    emit('track_vert', "Vertical |error|", np.abs(vert), group=G_PATH, unit='m',
         row_label="vertical |e|", help=PATH_HELP, run_help=coverage)
    if np.any(track_ok):
        lines.append(f"  signed mean         along: {weighted_mean(along, w):+.4f} (+ ahead of ref / - lagging)"
                     f"   lateral: {weighted_mean(lateral, w):+.4f} (+ left)   vertical: {weighted_mean(vert, w):+.4f} (+ above)")
        for mid, label, arr in [('track_along_signed', "Along-track bias (+ ahead / - lagging)", along),
                                ('track_lateral_signed', "Lateral bias (+ left of path)", lateral),
                                ('track_vert_signed', "Vertical bias (+ above path)", vert)]:
            collector.metric(core, mid, weighted_mean(arr, w), group=G_PATH, unit='m', label=label,
                             better='abs_lower', help=PATH_HELP)
    lines.append("")

    # Pure path adherence: every sample projected onto the reference trajectory as a curve
    # through all of its CSV points (not the control-rate ref_state samples), so being early
    # or late costs nothing and only leaving the path does. Unlike the cross-track row above
    # this is the true point-to-curve distance, with no timing and no curvature leaking into it.
    path_dist = data['path_dist'][win]
    path_off = data['path_off'][win]
    path_off_xy = np.linalg.norm(path_off[:, :2], axis=1)

    GEOM_HELP = ("Distance from the drone to the closest point on the reference trajectory, treating "
                 "it as a curve through every CSV point and ignoring when the drone got there. This is "
                 "the strict version of cross-track error: timing is removed, so a controller that lags "
                 "but stays on the line scores well. The closest point is found by sliding along the "
                 "path from where the reference was at that moment, so where the trajectory crosses or "
                 "folds back on itself the match stays on the drone's own pass.")
    MOVING_HELP = (GEOM_HELP + " This row is restricted to the same samples as the cross-track rows "
                   f"(|v_ref| >= {TRACK_FRAME_MIN_SPEED} m/s), so the two are directly comparable; the "
                   "full-window row above also contains the slow run-in and run-out.")
    lines.append("Path adherence [m]  (distance to the reference path as a curve, timing removed)")
    lines.append(STATS_HEADER)
    emit('path_dist', "Distance to path (3D)", path_dist, group=G_GEOM, unit='m',
         row_label="distance to path", help=GEOM_HELP)
    emit('path_dist_moving', "Distance to path (moving only)", np.where(track_ok, path_dist, np.nan),
         group=G_GEOM, unit='m', row_label="  ...moving only", help=MOVING_HELP, run_help=coverage)
    emit('path_dist_xy', "Horizontal offset from path", path_off_xy, group=G_GEOM, unit='m',
         row_label="horizontal offset", help=GEOM_HELP)
    emit('path_dist_z', "Vertical offset from path", np.abs(path_off[:, 2]), group=G_GEOM, unit='m',
         row_label="vertical offset", help=GEOM_HELP)
    path_z_bias = weighted_mean(path_off[:, 2], w)
    lines.append(f"  signed mean         vertical: {path_z_bias:+.4f} (+ above the path)")
    collector.metric(core, 'path_dist_z_signed', path_z_bias, group=G_GEOM, unit='m',
                     label="Vertical bias off the path (+ above)", better='abs_lower', help=GEOM_HELP)
    lines.append("")

    # Does the controller degrade specifically in the aggressive segments?
    ref_speed = np.linalg.norm(ref_vel, axis=1)
    lines.append("Position error vs reference speed")
    if np.std(ref_speed) > 1e-9:
        cov = np.cov(ref_speed, err_3d, aweights=w)
        corr = float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]))
        lines.append(f"  Pearson r (|v_ref| vs 3D error): {corr:+.3f}")
        collector.metric(core, 'speed_corr', corr, group=G_SPEED, unit='', better='neutral',
                         label="Correlation of error with reference speed",
                         help="Pearson r between |v_ref| and the 3D position error. Near +1 the "
                              "controller only struggles when the trajectory gets fast; near 0 the "
                              "error is there regardless of speed.")
    lines.append(f"  {'|v_ref| bin [m/s]':<22}{'time [s]':>9}{'mean':>9}{'median':>9}{'max':>9}{'p95':>9}")
    for lo, hi in zip(SPEED_BINS[:-1], SPEED_BINS[1:]):
        sel = (ref_speed >= lo) & (ref_speed < hi)
        label = f"  {lo:4.1f} - {'inf' if np.isinf(hi) else f'{hi:4.1f}'}"
        s = series_stats(np.where(sel, err_3d, np.nan), w)
        if s is None:
            lines.append(f"{label:<24}{0.0:9.2f}")
            continue
        t_bin = float(w[sel].sum())
        lines.append(f"{label:<24}{t_bin:9.2f}{s['mean']:9.4f}{s['median']:9.4f}{s['max']:9.4f}{s['p95']:9.4f}")
        bin_name = f"{lo:.1f}+ m/s" if np.isinf(hi) else f"{lo:.1f} - {hi:.1f} m/s"
        collector.metric(core, f'speed_bin_{lo}',
                         {k: s[k] for k in ('mean', 'median', 'p95', 'max')},
                         group=G_SPEED, unit='m', label=f"3D error at {bin_name}",
                         help="The same position error, bucketed by how fast the reference was "
                              "moving - this is where an approximation usually gives up first.",
                         run_help=f"{t_bin:.1f} s ({int(np.count_nonzero(sel))} samples) in this bucket")
    lines.append("")

    att_err_win = np.asarray(data['att_err'])[win]
    lines.append("Other tracking errors")
    lines.append(STATS_HEADER)
    emit('err_vel', "Velocity error", np.asarray(data['vel_err'])[win], group=G_OTHER, unit='m/s',
         row_label="velocity [m/s]", help="Norm of the velocity difference to the reference.")
    emit('err_ome', "Body rates error", np.asarray(data['ome_err'])[win], group=G_OTHER, unit='rad/s',
         row_label="body rates [rad/s]", help="Norm of the body-rate difference to the reference.")
    emit('err_att', "Attitude error (total)", att_err_win, group=G_OTHER, unit='rad',
         row_label="attitude [rad]", help="Full rotation angle between actual and reference attitude.")
    emit('err_head', "Heading (yaw) error", np.asarray(data['head_err'])[win], group=G_OTHER, unit='rad',
         row_label="heading [rad]", help="Yaw component alone.")
    emit('err_tilt', "Tilt error (attitude without heading)", np.asarray(data['tilt_err'])[win],
         group=G_OTHER, unit='rad', row_label="tilt [rad]",
         help="Angle between the actual and reference body z-axes - the part of the attitude error "
              "that actually steers the drone.")

    # Reference channel sanity
    n_bad_quat = int(np.count_nonzero(np.isnan(att_err_win)))
    if n_bad_quat:
        lines.append(f"  [!] {n_bad_quat} sample(s) dropped from the attitude rows: logged ref quaternion was not unit norm")
        collector.note(core, f"{n_bad_quat} sample(s) dropped from the attitude metrics: the logged "
                             f"reference quaternion was not unit norm.")
    ref_ome_dead = weighted_mean(np.asarray(data['ref_ome_mag'])[win] < 1e-9, w)
    if ref_ome_dead > 0.05:
        lines.append(f"  Note: the reference tracker emits a zero body-rate reference ({100 * ref_ome_dead:.1f} % of the"
                     f" window), so the body rates row measures |actual body rates| (aggressiveness), not a deviation")
        collector.note(core, f"the reference tracker emits a zero body-rate reference for "
                             f"{100 * ref_ome_dead:.1f} % of the window, so 'body rates error' measures "
                             f"|actual body rates| (aggressiveness), not a deviation.")
    lines.append("")

    lines.append("Constraint violations (window)")
    for label, key in [("low thrust", 'lt'), ("high thrust", 'ht'), ("high rates", 'hr')]:
        flags = np.asarray(data[key], dtype=bool)[win]
        n_flag = int(np.count_nonzero(flags))
        t_flag = float(w[flags].sum())
        pct_flag = 100.0 * t_flag / w.sum() if w.sum() > 0 else 0.0
        lines.append(f"  {label:<14}{n_flag:7d} steps ({pct_flag:6.2f} % of the time)   {t_flag:7.2f} s")
        collector.metric(core, f'viol_{key}', pct_flag,
                         group=G_VIOL, unit='%', label=f"{label.capitalize()} violation",
                         help="Share of the window the controller spent outside its command limits.",
                         run_help=f"{n_flag} steps, {t_flag:.2f} s")
    lines.append("")

    # derivatives are taken on the real time between samples (see extract_run), already per second
    lines.append("Control output effort / smoothness (raw, unsmoothed)")
    lines.append(EFFORT_HEADER)

    EFFORT_HELP = ("Rate of change of the command itself, raw and unsmoothed. High values mean a "
                   "chattering output - the same tracking error bought with a rougher command.")

    def emit_effort(mid, label, values, *, unit, row_label):
        stats = effort_stats(values, w)
        lines.append(effort_row(row_label, stats))
        if stats is not None:
            collector.metric(core, mid, stats, group=G_EFFORT, unit=unit, label=label, help=EFFORT_HELP,
                             stats=['mean_abs', 'rms', 'max_abs'])

    emit_effort('effort_thrust', "Thrust rate d(thrust)/dt", np.asarray(data['thrust_diff'])[win],
                unit='1/s', row_label="d(thrust)/dt [1/s]")
    br_diff = np.asarray(data['b_rates_diff'])[win]
    for j, axis in enumerate(['roll', 'pitch', 'yaw']):
        emit_effort(f'effort_{axis}', f"{axis.capitalize()} rate d({axis} rate)/dt", br_diff[:, j],
                    unit='rad/s²', row_label=f"d({axis} rate)/dt [rad/s^2]")
    lines.append("")

    # per solve, not per second: every control step counts once, however long it covered
    comp = np.asarray(data['comp_time'])[win]
    lines.append("Computation time [us]")
    lines.append(f"  Average:     {np.mean(comp):.2f} us")
    lines.append(f"  Median:      {np.median(comp):.2f} us")
    lines.append(f"  Max:         {np.max(comp):.2f} us")
    lines.append(f"  Variance:    {np.var(comp):.2f} us^2")
    lines.append(f"  P95 / P99:   {np.percentile(comp, 95):.2f} / {np.percentile(comp, 99):.2f} us")
    lines.append(f"  Top 10 Avg:  {np.mean(np.sort(comp)[-10:]):.2f} us")
    collector.metric(core, 'comp_time',
                     {'mean': np.mean(comp), 'median': np.median(comp),
                      'p95': np.percentile(comp, 95), 'p99': np.percentile(comp, 99),
                      'max': np.max(comp), 'top10': np.mean(np.sort(comp)[-10:]), 'var': np.var(comp)},
                     group=G_COMP, unit='µs', label="Computation time",
                     help="Solver / inference time per control step. The tail (p99, max, top-10) is "
                          "what decides whether the controller holds its rate, not the average.",
                     stats=['mean', 'median', 'p95', 'p99', 'max', 'top10', 'var'])
    lines.append("")

report = "\n".join(lines)
with open(STATS_FILENAME, "w") as f:
    f.write(report + "\n")
print(report)

print(f"Statistics saved to {STATS_FILENAME}")
print(f"Interactive comparison: {write_dashboard(collector, DASHBOARD_FILENAME)}")
print("All plots generated and saved successfully!")
