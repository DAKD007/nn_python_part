'''
Parts of this code were generated using LLMs, such as Gemini or ChatGPT!
This is a non-critical script used for generating comparison graphs and 3D heatmaps.
'''

import plotly.graph_objects as go
import matplotlib.pyplot as plt
import numpy as np
import os
import torch
import math
from scipy.spatial.transform import Rotation as R
from scipy.spatial import cKDTree

# ==============================================================================
# DATA STRUCTURES
# ==============================================================================
class IDX:
    POS = slice(0, 3)    
    ATT = slice(3, 7)    
    VEL = slice(7, 10)   
    OME = slice(10, 13)  
    SIZE = 13

class DroneState:
    def __init__(self, state_tensor):
        self.pos = state_tensor[IDX.POS]
        self.att = state_tensor[IDX.ATT]
        self.vel = state_tensor[IDX.VEL]
        self.ome = state_tensor[IDX.OME]

class CompStruct:
    def __init__(self, cur_state_tensor, ref_state_tensor, low_t, high_t, high_r, comput_time, b_rates_out, thrust_out):
        self.cur_state = DroneState(cur_state_tensor)
        self.ref_state = DroneState(ref_state_tensor)
        self.low_t = int(low_t.item())
        self.high_t = int(high_t.item())
        self.high_r = int(high_r.item())
        
        self.comput_time = comput_time.item()
        self.b_rates_out = b_rates_out.cpu().numpy()
        self.thrust_out = thrust_out.item()

def load_and_prep_multiple_datasets(filepaths, config_dict=None):
    if config_dict is None: config_dict = {}
    default_folder_path = "/home/horna/nmpc_workspace/src/fast_nmpc/packages/controller_module/data/"
    all_datasets = {}

    for filepath in filepaths:
        expanded_path = os.path.expanduser(filepath)
        full_path = expanded_path if os.path.dirname(expanded_path) else os.path.join(default_folder_path, expanded_path)
            
        if not os.path.exists(full_path):
            print(f"Warning: {full_path} not found! Skipping...")
            continue
            
        module = torch.jit.load(full_path)
        data = {name: param for name, param in module.named_parameters(recurse=False)}
        data.update({name: buffer for name, buffer in module.named_buffers(recurse=False)})
        
        try:
            cur_state_tensor = data["cur_state"].clone()
            ref_state_tensor = data["ref_state"].clone()
            low_t_tensor = data["low_thrust_flag"]
            high_t_tensor = data["high_thrust_flag"]
            high_r_tensor = data.get("body_rates_flag", data.get("nody_rates_flag"))
            comput_time_tensor = data["comput_time"]
            b_rates_out_tensor = data.get("b_rates_out", data.get("body_rates_out"))
            thrust_out_tensor = data["thrust_out"]
        except KeyError as e:
            print(f"\n[!] Error loading '{full_path}'. Available keys: {list(data.keys())}")
            raise e

        ds_config = config_dict.get(filepath, {})
        shift_vals = ds_config.get("shift", [0.0, 0.0, 0.0])
        cut_steps = ds_config.get("cut", 0)

        if cut_steps > 0:
            cur_state_tensor = cur_state_tensor[cut_steps:]
            ref_state_tensor = ref_state_tensor[cut_steps:]
            low_t_tensor = low_t_tensor[cut_steps:]
            high_t_tensor = high_t_tensor[cut_steps:]
            high_r_tensor = high_r_tensor[cut_steps:]
            comput_time_tensor = comput_time_tensor[cut_steps:]
            b_rates_out_tensor = b_rates_out_tensor[cut_steps:]
            thrust_out_tensor = thrust_out_tensor[cut_steps:]

        if any(v != 0.0 for v in shift_vals):
            shift_tensor = torch.tensor(shift_vals, device=cur_state_tensor.device, dtype=cur_state_tensor.dtype)
            cur_state_tensor[:, IDX.POS] += shift_tensor
            ref_state_tensor[:, IDX.POS] += shift_tensor

        N = cur_state_tensor.shape[0]
        file_trajectory = [CompStruct(
            cur_state_tensor[i], ref_state_tensor[i],
            low_t_tensor[i], high_t_tensor[i], high_r_tensor[i],
            comput_time_tensor[i], b_rates_out_tensor[i], thrust_out_tensor[i]
        ) for i in range(N)]
            
        all_datasets[filepath] = file_trajectory

    if not all_datasets: raise FileNotFoundError("No valid dataset files found!")
    return all_datasets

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
# CONFIGURATION
# ==============================================================================
QUAT_FORMAT = 'xyzw'

MAX_ERROR_THRESHOLD = 1.0

ARROW_INTERVAL_3D = 40  
ARROW_INTERVAL_2D = 80  
ARROW_SIZE_3D = 0.2
ARROW_SCALE_2D = 50     

HOVER_THRESHOLD = 0.0005
HOVER_MAX_GAP = 1000           
HOVER_FORCE_START_STEPS = 1
HOVER_PAD_STEPS_START = 200
HOVER_PAD_STEPS_END = 250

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
COLOR_LOW_T = 'cyan'
COLOR_HIGH_T = 'red'
COLOR_HIGH_R = 'orange'

DATASET_CONFIG = {
    "~/python_wsc/nn_project/helpers/compRealFlight_2_simpRealFlight_rtk_2g.pt":  
    {
        "shift": [0.0, 0.0, 0.0],
        "cut": 10,
        "rotate_z_deg": 0.0,
        "legend_name": "simple state NN"
    },
    "~/python_wsc/nn_project/helpers/compRealFlight_2_NMPCRealFlight_rtk_2g_fail_1.pt":  
    {
        "shift": [0.0, 0.0, 0.0],
        "cut": 10,
        "rotate_z_deg": 0.0,
        "legend_name": "NMPC, first flight"
    },
    "~/python_wsc/nn_project/helpers/compRealFlight_2_NMPCRealFlight_rtk_2g_fail_2.pt":  
    {
        "shift": [0.0, 0.0, 0.0],
        "cut": 10,
        "rotate_z_deg": 0.0,
        "legend_name": "NMPC, second flight"
    }
    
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
# DATA EXTRACTION & MATH HELPERS
# ==============================================================================
def calculate_moving_mask(x_ref, y_ref, z_ref, threshold, window=5, max_gap=HOVER_MAX_GAP, force_start=HOVER_FORCE_START_STEPS):
    u, v, w = np.gradient(x_ref), np.gradient(y_ref), np.gradient(z_ref)
    speed = np.sqrt(u**2 + v**2 + w**2)
    smoothed_speed = np.convolve(speed, np.ones(window)/window, mode='same')
    moving = smoothed_speed >= threshold
    moving[:force_start] = False
    
    is_hovering = ~moving
    gap_start = -1
    for i in range(len(is_hovering)):
        if not is_hovering[i]:  
            if gap_start == -1: gap_start = i
        else:  
            if gap_start != -1:
                if (i - gap_start) <= max_gap: is_hovering[gap_start:i] = True 
                gap_start = -1
    return ~is_hovering

def get_padded_mask(moving_mask, pad_start=HOVER_PAD_STEPS_START, pad_end=HOVER_PAD_STEPS_END):
    padded_mask = np.zeros_like(moving_mask, dtype=bool)
    moving_indices = np.where(moving_mask)[0]
    if len(moving_indices) > 0:
        first, last = moving_indices[0], moving_indices[-1]
        padded_mask[max(0, first - pad_start):min(len(moving_mask), last + pad_end)] = True
    return padded_mask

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

def match_trajectories_kdtree(source_pts, target_pts):
    tree = cKDTree(source_pts)
    _, indices = tree.query(target_pts)
    fractional_idx = np.zeros(len(target_pts))
    
    for i, idx_source in enumerate(indices):
        pt_target = target_pts[i]
        best_dist = float('inf')
        best_frac = float(idx_source)
        
        if idx_source < len(source_pts) - 1:
            p1, p2 = source_pts[idx_source], source_pts[idx_source + 1]
            v, w = p2 - p1, pt_target - p1
            c1, c2 = np.dot(w, v), np.dot(v, v)
            t = 0.0 if c1 <= 0 else (1.0 if c2 <= c1 else c1 / c2)
            dist = np.linalg.norm(pt_target - (p1 + t * v))
            if dist < best_dist:
                best_dist, best_frac = dist, idx_source + t
                
        if idx_source > 0:
            p1, p2 = source_pts[idx_source - 1], source_pts[idx_source]
            v, w = p2 - p1, pt_target - p1
            c1, c2 = np.dot(w, v), np.dot(v, v)
            t = 0.0 if c1 <= 0 else (1.0 if c2 <= c1 else c1 / c2)
            dist = np.linalg.norm(pt_target - (p1 + t * v))
            if dist < best_dist:
                best_dist, best_frac = dist, (idx_source - 1) + t
                
        fractional_idx[i] = best_frac
    return fractional_idx

def get_quat_for_scipy(q_tensor, fmt=QUAT_FORMAT):
    q = q_tensor.cpu().numpy()
    if fmt.lower() == 'wxyz':
        return np.array([q[1], q[2], q[3], q[0]])
    return q

def get_euler_from_quat(q_tensor):
    q_np = get_quat_for_scipy(q_tensor)
    try:
        r = R.from_quat(q_np)
        # ZYX gives Yaw, Pitch, Roll. We return Roll, Pitch, Yaw
        yaw, pitch, roll = r.as_euler('ZYX', degrees=False)
        return roll, pitch, yaw
    except Exception:
        return 0.0, 0.0, 0.0

def compute_attitude_components(q_cur_tensor, q_ref_tensor):
    q_cur_np = get_quat_for_scipy(q_cur_tensor)
    q_ref_np = get_quat_for_scipy(q_ref_tensor)
    try:
        r_cur, r_ref = R.from_quat(q_cur_np), R.from_quat(q_ref_np)
        
        # Tilt Error (angle between Z axes)
        z_cur, z_ref = r_cur.apply([0, 0, 1]), r_ref.apply([0, 0, 1])
        tilt_dot = np.clip(np.dot(z_cur, z_ref), -1.0, 1.0)
        tilt_error = math.acos(tilt_dot)
        
        # Heading Error (Yaw difference)
        yaw_cur, yaw_ref = r_cur.as_euler('zyx')[0], r_ref.as_euler('zyx')[0]
        heading_error = abs((yaw_cur - yaw_ref + math.pi) % (2 * math.pi) - math.pi)
        
        # Total Error
        dot = torch.clamp(torch.abs(torch.sum(q_cur_tensor * q_ref_tensor)), max=1.0).item()
        total_error = 2.0 * math.acos(dot)
        
        return total_error, heading_error, tilt_error
    except Exception:
        return 0.0, 0.0, 0.0

# ==============================================================================
# EXTRACT MASTER
# ==============================================================================
datasets = load_and_prep_multiple_datasets(file_list, DATASET_CONFIG)
print("Datasets loaded...")

filenames = list(datasets.keys())
master_name = filenames[0]
master_trajectory = datasets[master_name]
master_core = get_core_name(master_name)

m_x_cur, m_y_cur, m_z_cur, m_x_ref, m_y_ref, m_z_ref = [], [], [], [], [], []
m_lt, m_ht, m_hr, m_comp_time, m_b_rates, m_thrust = [], [], [], [], [], []

# Additional Tracking Lists
m_vel_err, m_ome_err, m_att_err, m_head_err, m_tilt_err = [], [], [], [], []
m_ref_euler, m_cur_euler = [], []

for step in master_trajectory:
    c_pos, r_pos = step.cur_state.pos, step.ref_state.pos
    m_x_cur.append(c_pos[0].item()); m_y_cur.append(c_pos[1].item()); m_z_cur.append(c_pos[2].item())
    m_x_ref.append(r_pos[0].item()); m_y_ref.append(r_pos[1].item()); m_z_ref.append(r_pos[2].item())
    m_lt.append(step.low_t); m_ht.append(step.high_t); m_hr.append(step.high_r)
    m_comp_time.append(step.comput_time)
    m_b_rates.append(step.b_rates_out)
    m_thrust.append(step.thrust_out)

    # Compute Errors
    m_vel_err.append(torch.norm(step.cur_state.vel - step.ref_state.vel).item())
    m_ome_err.append(torch.norm(step.cur_state.ome - step.ref_state.ome).item())
    tot_err, head_err, tilt_err = compute_attitude_components(step.cur_state.att, step.ref_state.att)
    m_att_err.append(tot_err); m_head_err.append(head_err); m_tilt_err.append(tilt_err)

    # Extract raw Euler angles for debugging flips
    m_ref_euler.append(get_euler_from_quat(step.ref_state.att))
    m_cur_euler.append(get_euler_from_quat(step.cur_state.att))

m_x_arr, m_y_arr, m_z_arr = np.array(m_x_cur), np.array(m_y_cur), np.array(m_z_cur)
m_x_ref_arr, m_y_ref_arr, m_z_ref_arr = np.array(m_x_ref), np.array(m_y_ref), np.array(m_z_ref)
m_comp_time, m_b_rates, m_thrust = np.array(m_comp_time), np.array(m_b_rates), np.array(m_thrust)
m_vel_err, m_ome_err = np.array(m_vel_err), np.array(m_ome_err)
m_att_err, m_head_err, m_tilt_err = np.array(m_att_err), np.array(m_head_err), np.array(m_tilt_err)

m_ref_euler = np.array(m_ref_euler)
m_cur_euler = np.array(m_cur_euler)

m_moving = calculate_moving_mask(m_x_ref_arr, m_y_ref_arr, m_z_ref_arr, HOVER_THRESHOLD)
m_moving_padded = get_padded_mask(m_moving)

m_rot_deg = DATASET_CONFIG[master_name].get("rotate_z_deg", 0.0)
if m_rot_deg != 0.0 and np.any(m_moving_padded):
    pivot_idx = np.where(m_moving_padded)[0][0]
    p_x, p_y = m_x_arr[pivot_idx], m_y_arr[pivot_idx]
    m_x_arr, m_y_arr = rotate_2d(m_x_arr, m_y_arr, p_x, p_y, m_rot_deg)
    m_x_ref_arr, m_y_ref_arr = rotate_2d(m_x_ref_arr, m_y_ref_arr, p_x, p_y, m_rot_deg)

m_ref_pts = np.column_stack((m_x_ref_arr, m_y_ref_arr, m_z_ref_arr))
m_cur_pts = np.column_stack((m_x_arr, m_y_arr, m_z_arr))
master_error = list(np.sqrt((m_x_arr - m_x_ref_arr)**2 + (m_y_arr - m_y_ref_arr)**2 + (m_z_arr - m_z_ref_arr)**2))

m_lt_idx = np.where(np.array(m_lt, dtype=bool))[0]
m_ht_idx = np.where(np.array(m_ht, dtype=bool))[0]
m_hr_idx = np.where(np.array(m_hr, dtype=bool))[0]
m_thrust_diff = np.gradient(m_thrust)
m_b_rates_diff = np.gradient(m_b_rates, axis=0)

m_u, m_v, m_w = np.gradient(m_x_arr), np.gradient(m_y_arr), np.gradient(m_z_arr)
m_norm = np.sqrt(m_u**2 + m_v**2 + m_w**2) + 1e-8 
m_u, m_v, m_w = m_u/m_norm, m_v/m_norm, m_w/m_norm

# ==========================================================
# EXTRACT & MATCH APPROXIMATIONS
# ==========================================================
approx_data = {}
for name in filenames[1:]:
    traj = datasets[name]
    a_x, a_y, a_z, a_r_x, a_r_y, a_r_z = [], [], [], [], [], [] 
    a_lt, a_ht, a_hr, a_comp_time, a_b_rates, a_thrust = [], [], [], [], [], []
    a_vel_err, a_ome_err, a_att_err, a_head_err, a_tilt_err = [], [], [], [], []
    a_cur_euler = []
    
    for step in traj:
        c_pos, r_pos = step.cur_state.pos, step.ref_state.pos
        a_x.append(c_pos[0].item()); a_y.append(c_pos[1].item()); a_z.append(c_pos[2].item())
        a_r_x.append(r_pos[0].item()); a_r_y.append(r_pos[1].item()); a_r_z.append(r_pos[2].item())
        a_lt.append(step.low_t); a_ht.append(step.high_t); a_hr.append(step.high_r)
        a_comp_time.append(step.comput_time)
        a_b_rates.append(step.b_rates_out)
        a_thrust.append(step.thrust_out)

        # Compute Errors
        a_vel_err.append(torch.norm(step.cur_state.vel - step.ref_state.vel).item())
        a_ome_err.append(torch.norm(step.cur_state.ome - step.ref_state.ome).item())
        tot_err, head_err, tilt_err = compute_attitude_components(step.cur_state.att, step.ref_state.att)
        a_att_err.append(tot_err); a_head_err.append(head_err); a_tilt_err.append(tilt_err)

        a_cur_euler.append(get_euler_from_quat(step.cur_state.att))
        
    a_x_arr, a_y_arr, a_z_arr = np.array(a_x), np.array(a_y), np.array(a_z)
    a_r_x_arr, a_r_y_arr, a_r_z_arr = np.array(a_r_x), np.array(a_r_y), np.array(a_r_z)
    a_comp_time, a_b_rates, a_thrust = np.array(a_comp_time), np.array(a_b_rates), np.array(a_thrust)
    a_vel_err, a_ome_err = np.array(a_vel_err), np.array(a_ome_err)
    a_att_err, a_head_err, a_tilt_err = np.array(a_att_err), np.array(a_head_err), np.array(a_tilt_err)
    a_cur_euler = np.array(a_cur_euler)
    
    a_moving = calculate_moving_mask(a_r_x_arr, a_r_y_arr, a_r_z_arr, HOVER_THRESHOLD)
    a_moving_padded = get_padded_mask(a_moving)
    
    a_rot_deg = DATASET_CONFIG[name].get("rotate_z_deg", 0.0)
    if a_rot_deg != 0.0 and np.any(a_moving_padded):
        pivot_idx = np.where(a_moving_padded)[0][0]
        p_x, p_y = a_x_arr[pivot_idx], a_y_arr[pivot_idx]
        a_x_arr, a_y_arr = rotate_2d(a_x_arr, a_y_arr, p_x, p_y, a_rot_deg)
        a_r_x_arr, a_r_y_arr = rotate_2d(a_r_x_arr, a_r_y_arr, p_x, p_y, a_rot_deg)

    a_r_pts = np.column_stack((a_r_x_arr, a_r_y_arr, a_r_z_arr))
    a_c_pts = np.column_stack((a_x_arr, a_y_arr, a_z_arr))
    
    fractional_m_idx = match_trajectories_kdtree(m_ref_pts, a_r_pts)
    valid_m = ~np.isnan(fractional_m_idx)
    mx_interp, my_interp, mz_interp = np.full(len(a_r_pts), np.nan), np.full(len(a_r_pts), np.nan), np.full(len(a_r_pts), np.nan)
    
    if np.any(valid_m):
        m_idx_arr = np.arange(len(m_cur_pts))
        mx_interp[valid_m] = np.interp(fractional_m_idx[valid_m], m_idx_arr, m_cur_pts[:, 0])
        my_interp[valid_m] = np.interp(fractional_m_idx[valid_m], m_idx_arr, m_cur_pts[:, 1])
        mz_interp[valid_m] = np.interp(fractional_m_idx[valid_m], m_idx_arr, m_cur_pts[:, 2])

    a_error_to_master = np.sqrt((a_c_pts[:,0] - mx_interp)**2 + (a_c_pts[:,1] - my_interp)**2 + (a_c_pts[:,2] - mz_interp)**2)
    a_error_to_ref = np.sqrt((a_c_pts[:,0] - a_r_pts[:,0])**2 + (a_c_pts[:,1] - a_r_pts[:,1])**2 + (a_c_pts[:,2] - a_r_pts[:,2])**2)
    
    a_thrust_diff = np.gradient(a_thrust)
    a_b_rates_diff = np.gradient(a_b_rates, axis=0)
    
    a_u, a_v, a_w = np.gradient(a_x_arr), np.gradient(a_y_arr), np.gradient(a_z_arr)
    a_norm = np.sqrt(a_u**2 + a_v**2 + a_w**2) + 1e-8
    a_u, a_v, a_w = a_u/a_norm, a_v/a_norm, a_w/a_norm
        
    approx_data[name] = {
        'x': a_x_arr, 'y': a_y_arr, 'z': a_z_arr, 
        'error_to_master': a_error_to_master, 'error_to_ref': a_error_to_ref,
        'vel_err': a_vel_err, 'ome_err': a_ome_err, 
        'att_err': a_att_err, 'head_err': a_head_err, 'tilt_err': a_tilt_err,
        'cur_euler': a_cur_euler,
        'u': a_u, 'v': a_v, 'w': a_w, 'moving': a_moving,
        'lt_idx': np.where(np.array(a_lt, dtype=bool))[0],
        'ht_idx': np.where(np.array(a_ht, dtype=bool))[0],
        'hr_idx': np.where(np.array(a_hr, dtype=bool))[0],
        'comp_time': a_comp_time, 'thrust_diff': a_thrust_diff, 'b_rates_diff': a_b_rates_diff,
        'r_pts': a_r_pts
    }

# ==============================================================================
# HOVER / NON-MOVING INDICES PRINT
# ==============================================================================
print("\n=== Hover / Non-Moving Indices ===")
m_hover_idx = np.where(~m_moving)[0]
print(f"{master_name} (len={len(m_moving)}) -> idxs: {format_ranges(m_hover_idx)} are non moving")

for name, data in approx_data.items():
    a_hover_idx = np.where(~data['moving'])[0]
    print(f"{name} (len={len(data['moving'])}) -> idxs: {format_ranges(a_hover_idx)} are non moving")
print("==================================\n")

# ==============================================================================
# 3D PLOTTING (Plotly)
# ==============================================================================
def apply_hover_mask(arr, mask):
    arr_masked = np.array(arr, dtype=float).copy()
    arr_masked[~mask] = np.nan
    return arr_masked

fig = go.Figure()

fig.add_trace(go.Scatter3d(
    x=apply_hover_mask(m_x_ref_arr, m_moving_padded), y=apply_hover_mask(m_y_ref_arr, m_moving_padded), z=apply_hover_mask(m_z_ref_arr, m_moving_padded),
    mode='lines', line=dict(color='rgba(102,255,0,1)', width=2, dash='solid'), name='Reference Trajectory'
))

fig.add_trace(go.Scatter3d(
    x=apply_hover_mask(m_x_arr, m_moving_padded), y=apply_hover_mask(m_y_arr, m_moving_padded), z=apply_hover_mask(m_z_arr, m_moving_padded),
    mode='lines',
    line=dict(
        color=apply_hover_mask(master_error, m_moving_padded),    
        colorscale="Inferno", width=4, showscale=True, cmin=0, cmax=MAX_ERROR_THRESHOLD,      
        colorbar=dict(title=f"Err: {master_core} to Ref", x=1.0, thickness=15) 
    ), showlegend=False, name=f'{master_core}'
))

fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode='lines', line=dict(color='blue', width=4), showlegend=True, name=f'{master_core}'))

m_idx_3d = np.arange(0, len(m_x_arr), ARROW_INTERVAL_3D)
m_idx_3d = m_idx_3d[m_moving_padded[m_idx_3d]]  

if len(m_idx_3d) > 0:
    fig.add_trace(go.Cone(
        x=m_x_arr[m_idx_3d], y=m_y_arr[m_idx_3d], z=m_z_arr[m_idx_3d], u=m_u[m_idx_3d], v=m_v[m_idx_3d], w=m_w[m_idx_3d],
        sizemode="raw", sizeref=ARROW_SIZE_3D, anchor="tail", colorscale=[[0, 'blue'], [1, 'blue']], showscale=False, hoverinfo='skip', showlegend=False
    ))

def plot_violations_3d(fig, x, y, z, lt_idx, ht_idx, hr_idx, mask):
    for idx, c in zip([lt_idx, ht_idx, hr_idx], [COLOR_LOW_T, COLOR_HIGH_T, COLOR_HIGH_R]):
        valid = idx[mask[idx]] if len(idx) > 0 else []
        if len(valid) > 0:
            fig.add_trace(go.Scatter3d(x=x[valid], y=y[valid], z=z[valid], mode='markers',
                marker=dict(symbol='square', size=MARKER_SIZE_3D, color=c, line=dict(color='black', width=1)), showlegend=False, hoverinfo='skip'))

plot_violations_3d(fig, m_x_arr, m_y_arr, m_z_arr, m_lt_idx, m_ht_idx, m_hr_idx, m_moving_padded)

for i, (name, data) in enumerate(approx_data.items()):
    approx_core = get_core_name(name)
    cone_color = COLORS_2D[i % len(COLORS_2D)] 
    colorbar_x_pos = 1.2 + (i * 0.2)
    a_moving_padded = get_padded_mask(data['moving'])
    
    fig.add_trace(go.Scatter3d(
        x=apply_hover_mask(data['x'], a_moving_padded), y=apply_hover_mask(data['y'], a_moving_padded), z=apply_hover_mask(data['z'], a_moving_padded),
        mode='lines',
        line=dict(
            color=apply_hover_mask(data['error_to_ref'], a_moving_padded),    
            colorscale="Inferno", width=4, showscale=True, cmin=0, cmax=MAX_ERROR_THRESHOLD,      
            colorbar=dict(title=f"Err: {approx_core} to Ref", x=colorbar_x_pos, thickness=15) 
        ), showlegend=False, name=f'{approx_core}'
    ))
    fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode='lines', line=dict(color=cone_color, width=4), showlegend=True, name=f'{approx_core}'))
    plot_violations_3d(fig, data['x'], data['y'], data['z'], data['lt_idx'], data['ht_idx'], data['hr_idx'], a_moving_padded)
    
    a_idx_3d = np.arange(0, len(data['x']), ARROW_INTERVAL_3D)
    a_idx_3d = a_idx_3d[a_moving_padded[a_idx_3d]]
    if len(a_idx_3d) > 0:
        fig.add_trace(go.Cone(
            x=data['x'][a_idx_3d], y=data['y'][a_idx_3d], z=data['z'][a_idx_3d], u=data['u'][a_idx_3d], v=data['v'][a_idx_3d], w=data['w'][a_idx_3d],
            sizemode="raw", sizeref=ARROW_SIZE_3D, anchor="tail", colorscale=[[0, cone_color], [1, cone_color]], showscale=False, hoverinfo='skip', showlegend=False
        ))

for flag_name, flag_color in [('Viol: Low Thrust', COLOR_LOW_T), ('Viol: High Thrust', COLOR_HIGH_T), ('Viol: High Rates', COLOR_HIGH_R)]:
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
print("Generating 2D top-down vector graphic...")
plt.figure(figsize=(10, 8))

plt.plot(apply_hover_mask(m_x_ref_arr, m_moving_padded), apply_hover_mask(m_y_ref_arr, m_moving_padded), label='Reference', color='gray', linestyle='--', linewidth=2)
plt.plot(apply_hover_mask(m_x_arr, m_moving_padded), apply_hover_mask(m_y_arr, m_moving_padded), label=f'{master_core}', color='blue', linewidth=2)

m_idx_2d = np.arange(0, len(m_x_arr), ARROW_INTERVAL_2D)
m_idx_2d = m_idx_2d[m_moving_padded[m_idx_2d]]
if len(m_idx_2d) > 0:
    plt.quiver(m_x_arr[m_idx_2d], m_y_arr[m_idx_2d], m_u[m_idx_2d], m_v[m_idx_2d], color='blue', scale=ARROW_SCALE_2D, alpha=0.8, width=0.004, pivot='tail')

def plot_violations_2d(x, y, lt_idx, ht_idx, hr_idx, mask):
    for idx, c in zip([lt_idx, ht_idx, hr_idx], [COLOR_LOW_T, COLOR_HIGH_T, COLOR_HIGH_R]):
        valid = idx[mask[idx]] if len(idx) > 0 else []
        if len(valid) > 0: plt.scatter(x[valid], y[valid], c=c, marker='s', s=MARKER_SIZE_2D, edgecolors='black', zorder=5)

plot_violations_2d(m_x_arr, m_y_arr, m_lt_idx, m_ht_idx, m_hr_idx, m_moving_padded)

for i, (name, data) in enumerate(approx_data.items()):
    c, approx_core = COLORS_2D[i % len(COLORS_2D)], get_core_name(name)
    a_moving_padded = get_padded_mask(data['moving'])
    
    plt.plot(apply_hover_mask(data['x'], a_moving_padded), apply_hover_mask(data['y'], a_moving_padded), label=f'{approx_core}', color=c, linewidth=1.5, alpha=0.8)
    plot_violations_2d(data['x'], data['y'], data['lt_idx'], data['ht_idx'], data['hr_idx'], a_moving_padded)
             
    a_idx_2d = np.arange(0, len(data['x']), ARROW_INTERVAL_2D)
    a_idx_2d = a_idx_2d[a_moving_padded[a_idx_2d]]
    if len(a_idx_2d) > 0:
        plt.quiver(data['x'][a_idx_2d], data['y'][a_idx_2d], data['u'][a_idx_2d], data['v'][a_idx_2d], color=c, scale=ARROW_SCALE_2D, alpha=0.8, width=0.004, pivot='tail')

plt.scatter([], [], c=COLOR_LOW_T, marker='s', s=MARKER_SIZE_2D, edgecolors='black', label='Viol: Low Thrust')
plt.scatter([], [], c=COLOR_HIGH_T, marker='s', s=MARKER_SIZE_2D, edgecolors='black', label='Viol: High Thrust')
plt.scatter([], [], c=COLOR_HIGH_R, marker='s', s=MARKER_SIZE_2D, edgecolors='black', label='Viol: High Rates')

plt.title('Top-Down Trajectory View (X-Y Plane)', fontsize=14)
plt.xlabel('X Position (m)', fontsize=12)
plt.ylabel('Y Position (m)', fontsize=12)
plt.axis('equal'); plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(loc='upper left', bbox_to_anchor=(1.02, 1))

plt.savefig("top_down_trajectories.svg", format='svg', bbox_inches='tight')
print(f"Saved 2D plot as top_down_trajectories.svg")

# ==============================================================================
# Helper for Performance Plots
# ==============================================================================
def moving_median(data, window):
    if window % 2 == 0: window += 1  
    pad, n, result = window // 2, len(data), np.zeros_like(data)
    for i in range(n): result[i] = np.median(data[max(0, i - pad):min(n, i + pad + 1)])
    return result

# ==============================================================================
# PERFORMANCE METRICS PLOTTING
# ==============================================================================
print("Generating aligned performance and smoothness metrics...")

m_moving_indices = np.where(m_moving)[0]
if len(m_moving_indices) > 0:
    m_first, m_last = m_moving_indices[0], m_moving_indices[-1]
    m_start_move, m_end_move = max(0, m_first - HOVER_PAD_STEPS_START), min(len(m_moving), m_last + HOVER_PAD_STEPS_END)
else:
    m_first, m_last = 0, len(m_moving)
    m_start_move, m_end_move = 0, len(m_moving)

m_x_axis = np.arange(m_start_move, m_end_move)
t_x_axis = m_x_axis / 100.0  # Convert to Time (s)

aligned_approx_data = {}
for name, data in approx_data.items():
    m_pts_moving = m_ref_pts[m_first : m_last + 1]
    frac_a_moving = match_trajectories_kdtree(data['r_pts'], m_pts_moving)
    
    if m_first > m_start_move:
        steps_back = np.arange(m_first - m_start_move, 0, -1)
        padding_start = frac_a_moving[0] - steps_back
    else:
        padding_start = np.array([])
        
    if m_end_move > m_last + 1:
        steps_forward = np.arange(1, m_end_move - m_last)
        padding_end = frac_a_moving[-1] + steps_forward
    else:
        padding_end = np.array([])

    fractional_a_idx = np.concatenate([padding_start, frac_a_moving, padding_end])
    
    a_comp, a_thrust = np.full(len(m_x_axis), np.nan), np.full(len(m_x_axis), np.nan)
    a_br_x, a_br_y, a_br_z = np.full(len(m_x_axis), np.nan), np.full(len(m_x_axis), np.nan), np.full(len(m_x_axis), np.nan)
    a_err_m, a_err_r = np.full(len(m_x_axis), np.nan), np.full(len(m_x_axis), np.nan)
    a_err_vel, a_err_ome = np.full(len(m_x_axis), np.nan), np.full(len(m_x_axis), np.nan)
    a_err_att, a_err_head, a_err_tilt = np.full(len(m_x_axis), np.nan), np.full(len(m_x_axis), np.nan), np.full(len(m_x_axis), np.nan)
    
    a_eu_r, a_eu_p, a_eu_y = np.full(len(m_x_axis), np.nan), np.full(len(m_x_axis), np.nan), np.full(len(m_x_axis), np.nan)

    valid_a = ~np.isnan(fractional_a_idx)
    a_idx_arr = np.arange(len(data['comp_time']))
    
    if np.any(valid_a):
        a_comp[valid_a] = np.interp(fractional_a_idx[valid_a], a_idx_arr, data['comp_time'], left=np.nan, right=np.nan)
        a_thrust[valid_a] = np.interp(fractional_a_idx[valid_a], a_idx_arr, data['thrust_diff'], left=np.nan, right=np.nan)
        a_br_x[valid_a] = np.interp(fractional_a_idx[valid_a], a_idx_arr, data['b_rates_diff'][:, 0], left=np.nan, right=np.nan)
        a_br_y[valid_a] = np.interp(fractional_a_idx[valid_a], a_idx_arr, data['b_rates_diff'][:, 1], left=np.nan, right=np.nan)
        a_br_z[valid_a] = np.interp(fractional_a_idx[valid_a], a_idx_arr, data['b_rates_diff'][:, 2], left=np.nan, right=np.nan)
        
        a_err_m[valid_a] = np.interp(fractional_a_idx[valid_a], a_idx_arr, data['error_to_master'], left=np.nan, right=np.nan)
        a_err_r[valid_a] = np.interp(fractional_a_idx[valid_a], a_idx_arr, data['error_to_ref'], left=np.nan, right=np.nan)
        
        a_err_vel[valid_a] = np.interp(fractional_a_idx[valid_a], a_idx_arr, data['vel_err'], left=np.nan, right=np.nan)
        a_err_ome[valid_a] = np.interp(fractional_a_idx[valid_a], a_idx_arr, data['ome_err'], left=np.nan, right=np.nan)
        a_err_att[valid_a] = np.interp(fractional_a_idx[valid_a], a_idx_arr, data['att_err'], left=np.nan, right=np.nan)
        a_err_head[valid_a] = np.interp(fractional_a_idx[valid_a], a_idx_arr, data['head_err'], left=np.nan, right=np.nan)
        a_err_tilt[valid_a] = np.interp(fractional_a_idx[valid_a], a_idx_arr, data['tilt_err'], left=np.nan, right=np.nan)

        a_eu_r[valid_a] = np.interp(fractional_a_idx[valid_a], a_idx_arr, data['cur_euler'][:, 0], left=np.nan, right=np.nan)
        a_eu_p[valid_a] = np.interp(fractional_a_idx[valid_a], a_idx_arr, data['cur_euler'][:, 1], left=np.nan, right=np.nan)
        a_eu_y[valid_a] = np.interp(fractional_a_idx[valid_a], a_idx_arr, data['cur_euler'][:, 2], left=np.nan, right=np.nan)
    
    aligned_approx_data[name] = {
        'comp': a_comp, 'thrust': a_thrust,
        'b_rates': np.column_stack((a_br_x, a_br_y, a_br_z)),
        'error_to_master': a_err_m, 'error_to_ref': a_err_r,
        'vel_err': a_err_vel, 'ome_err': a_err_ome, 
        'att_err': a_err_att, 'head_err': a_err_head, 'tilt_err': a_err_tilt,
        'euler': np.column_stack((a_eu_r, a_eu_p, a_eu_y))
    }


# GRAPH: Euler Angles Tracking
fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
labels = ['Roll (rad)', 'Pitch (rad)', 'Yaw (rad)']

for j in range(3):
    m_ref_e_slice = np.unwrap(m_ref_euler[m_start_move:m_end_move, j])
    m_cur_e_slice = np.unwrap(m_cur_euler[m_start_move:m_end_move, j])
    
    # Plot Reference
    axs[j].plot(t_x_axis, m_ref_e_slice, label='Reference' if j==0 else "", color='black', linestyle='--', linewidth=1.5, alpha=0.8)
    # Plot Master
    axs[j].plot(t_x_axis, m_cur_e_slice, label=master_core if j==0 else "", color='blue', linewidth=1.5, alpha=0.8)
    
for i, (name, aligned_data) in enumerate(aligned_approx_data.items()):
    c, core_name, valid = COLORS_2D[i % len(COLORS_2D)], get_core_name(name), ~np.isnan(aligned_data['euler'][:, 0]) 
    if np.any(valid):
        for j in range(3):
            axs[j].plot(t_x_axis[valid], aligned_data['euler'][valid, j], label=core_name if j==0 else "", color=c, linewidth=1.0, alpha=0.8)

for j in range(3): 
    axs[j].set_ylabel(labels[j])
    axs[j].grid(True, linestyle=':', alpha=0.7)
    
axs[2].set_xlabel("Time (s)")
fig.legend(loc='upper right', bbox_to_anchor=(0.98, 0.98))
plt.tight_layout()
axs[0].set_title("Euler Angles Tracking (Actual vs Reference)")
plt.savefig("tracking_euler_angles.svg", format='svg', bbox_inches='tight')
plt.close()


# GRAPH 1: Computation Time
plt.figure(figsize=(10, 4))
m_comp_slice = m_comp_time[m_start_move:m_end_move]
m_comp_filtered = moving_median(m_comp_slice, COMP_MEDIAN_WINDOW)
plt.plot(t_x_axis, m_comp_filtered, label=master_core, color='blue', linewidth=1.5, alpha=0.9)

for i, (name, aligned_data) in enumerate(aligned_approx_data.items()):
    c, valid = COLORS_2D[i % len(COLORS_2D)], ~np.isnan(aligned_data['comp'])
    if np.any(valid):
        a_comp_filtered = moving_median(aligned_data['comp'][valid], COMP_MEDIAN_WINDOW)
        plt.plot(t_x_axis[valid], a_comp_filtered, label=get_core_name(name), color=c, linewidth=1.5, alpha=0.9)

plt.title(f'Computation Time (Median Filtered, Window={COMP_MEDIAN_WINDOW})'); plt.xlabel('Time (s)'); plt.ylabel('Computation time (\u03BCs)'); plt.legend(loc='best'); plt.grid(True, linestyle=':', alpha=0.7)
plt.savefig("computation_time.svg", format='svg', bbox_inches='tight')

# Shared Error plotting function 
def plot_error_metric(master_slice, aligned_key, ylabel, title, filename):
    plt.figure(figsize=(10, 4))
    if SMOOTH_ERROR: master_slice = moving_median(master_slice, ERROR_MEDIAN_WINDOW)
    
    auc_master = np.trapezoid(master_slice, x=t_x_axis)
    plt.plot(t_x_axis, master_slice, label=f'{master_core} (AUC: {auc_master:.2f})', color='blue', linewidth=1.5, alpha=0.9)

    for i, (name, aligned_data) in enumerate(aligned_approx_data.items()):
        c, valid = COLORS_2D[i % len(COLORS_2D)], ~np.isnan(aligned_data[aligned_key])
        if np.any(valid):
            a_err = aligned_data[aligned_key][valid]
            if SMOOTH_ERROR: a_err = moving_median(a_err, ERROR_MEDIAN_WINDOW)
            auc_val = np.trapezoid(a_err, x=t_x_axis[valid])
            plt.plot(t_x_axis[valid], a_err, label=f'{get_core_name(name)} (AUC: {auc_val:.2f})', color=c, linewidth=1.5, alpha=0.9)

    plt.title(title)
    plt.xlabel('Time (s)')
    plt.ylabel(ylabel)
    plt.legend(loc='best')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.savefig(filename, format='svg', bbox_inches='tight')
    plt.close()

title_suffix_err = f'{" (Median Filtered, Window=" + str(ERROR_MEDIAN_WINDOW) + ")" if SMOOTH_ERROR else ""}'

# Approximation Error to Master
plt.figure(figsize=(10, 4))
for i, (name, aligned_data) in enumerate(aligned_approx_data.items()):
    c, valid = COLORS_2D[i % len(COLORS_2D)], ~np.isnan(aligned_data['error_to_master'])
    if np.any(valid):
        a_err = aligned_data['error_to_master'][valid]
        if SMOOTH_ERROR: a_err = moving_median(a_err, ERROR_MEDIAN_WINDOW)
        auc_val = np.trapezoid(a_err, x=t_x_axis[valid])
        plt.plot(t_x_axis[valid], a_err, label=f'{get_core_name(name)} (AUC: {auc_val:.2f})', color=c, linewidth=1.5, alpha=0.9)
plt.title(f'Approximation Tracking Error Relative to {master_core}{title_suffix_err}'); plt.xlabel('Time (s)'); plt.ylabel('Error (m)'); plt.legend(loc='best'); plt.grid(True, linestyle=':', alpha=0.7)
plt.savefig("tracking_error_to_master.svg", format='svg', bbox_inches='tight')

# Path Error
m_error_slice = np.array(master_error)[m_start_move:m_end_move]
plot_error_metric(m_error_slice, 'error_to_ref', 'Error (m)', f'Tracking Path Error Relative to True Reference{title_suffix_err}', 'tracking_error_to_ref.svg')

# Velocity Error 
m_vel_slice = m_vel_err[m_start_move:m_end_move]
plot_error_metric(m_vel_slice, 'vel_err', 'Velocity Error (m/s)', f'Velocity Error Relative to True Reference{title_suffix_err}', 'tracking_error_velocity.svg')

# Body Rates Error 
m_ome_slice = m_ome_err[m_start_move:m_end_move]
plot_error_metric(m_ome_slice, 'ome_err', 'Body Rates Error (rad/s)', f'Body Rates Error Relative to True Reference{title_suffix_err}', 'tracking_error_body_rates.svg')

# Total Attitude (Quaternion) Error
m_att_slice = m_att_err[m_start_move:m_end_move]
plot_error_metric(m_att_slice, 'att_err', 'Attitude Error (rad)', f'Total Attitude Error Relative to True Reference{title_suffix_err}', 'tracking_error_attitude.svg')

# Heading (Yaw) Error
m_head_slice = m_head_err[m_start_move:m_end_move]
plot_error_metric(m_head_slice, 'head_err', 'Heading Error (rad)', f'Heading (Yaw) Error Relative to True Reference{title_suffix_err}', 'tracking_error_heading.svg')

# Tilt (Roll/Pitch) Error
m_tilt_slice = m_tilt_err[m_start_move:m_end_move]
plot_error_metric(m_tilt_slice, 'tilt_err', 'Tilt Error (rad)', f'Attitude Error without Heading (Tilt Error){title_suffix_err}', 'tracking_error_tilt.svg')

def get_robust_ylim(data_list, pct=99.5, margin=0.25):
    all_data = np.concatenate([d[~np.isnan(d)] for d in data_list if len(d[~np.isnan(d)]) > 0])
    if len(all_data) == 0: return None
    max_normal = max(1e-4, np.percentile(np.abs(all_data), pct))
    return -max_normal * (1.0 + margin), max_normal * (1.0 + margin)

# GRAPH 3: Thrust Smoothness
plt.figure(figsize=(10, 4))
m_thrust_slice = m_thrust_diff[m_start_move:m_end_move]
if SMOOTH_THRUST: m_thrust_slice = moving_median(m_thrust_slice, THRUST_MEDIAN_WINDOW)
plt.plot(t_x_axis, m_thrust_slice, label=master_core, color='blue', linewidth=1.0, alpha=0.8)
all_thrust_data = [m_thrust_slice]

for i, (name, aligned_data) in enumerate(aligned_approx_data.items()):
    c, valid = COLORS_2D[i % len(COLORS_2D)], ~np.isnan(aligned_data['thrust'])
    if np.any(valid):
        a_thr = aligned_data['thrust'][valid]
        if SMOOTH_THRUST: a_thr = moving_median(a_thr, THRUST_MEDIAN_WINDOW)
        plt.plot(t_x_axis[valid], a_thr, label=get_core_name(name), color=c, linewidth=1.0, alpha=0.8)
        all_thrust_data.append(a_thr)

title_thr = f'Thrust Output Smoothness'
plt.xlabel('Time (s)'); plt.ylabel('d(Thrust) / dt'); plt.legend(loc='upper right', bbox_to_anchor=(0.99, 0.99)); plt.grid(True, linestyle=':', alpha=0.7)
plt.title(title_thr); plt.savefig("thrust_smoothness_full.svg", format='svg', bbox_inches='tight')

ylims = get_robust_ylim(all_thrust_data)
if ylims: plt.ylim(ylims)
plt.title(title_thr + ' (Zoomed / Outliers Ignored)'); plt.savefig("thrust_smoothness_zoomed.svg", format='svg', bbox_inches='tight'); plt.close()

# GRAPH 4: Body Rates Smoothness
fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
labels, all_brates_data = ['Roll', 'Pitch', 'Yaw'], [[], [], []]

for j in range(3):
    m_br_slice = m_b_rates_diff[m_start_move:m_end_move, j]
    if SMOOTH_BRATES: m_br_slice = moving_median(m_br_slice, BRATES_MEDIAN_WINDOW)
    axs[j].plot(t_x_axis, m_br_slice, label=master_core if j==0 else "", color='blue', linewidth=1.0, alpha=0.8)
    all_brates_data[j].append(m_br_slice)
    
for i, (name, aligned_data) in enumerate(aligned_approx_data.items()):
    c, core_name, valid = COLORS_2D[i % len(COLORS_2D)], get_core_name(name), ~np.isnan(aligned_data['b_rates'][:, 0]) 
    if np.any(valid):
        for j in range(3):
            a_br_slice = aligned_data['b_rates'][valid, j]
            if SMOOTH_BRATES: a_br_slice = moving_median(a_br_slice, BRATES_MEDIAN_WINDOW)
            axs[j].plot(t_x_axis[valid], a_br_slice, label=core_name if j==0 else "", color=c, linewidth=1.0, alpha=0.8)
            all_brates_data[j].append(a_br_slice)

for j in range(3): axs[j].set_ylabel(f"d({labels[j]}) / dt"); axs[j].grid(True, linestyle=':', alpha=0.7)
axs[2].set_xlabel("Time (s)"); fig.legend(loc='upper right', bbox_to_anchor=(0.98, 0.98)); plt.tight_layout()

title_br = f"Body Rates Output Smoothness"
axs[0].set_title(title_br); plt.savefig("body_rates_smoothness_full.svg", format='svg', bbox_inches='tight')
axs[0].set_title(title_br + " (Zoomed / Outliers Ignored)")
for j in range(3):
    ylims = get_robust_ylim(all_brates_data[j])
    if ylims: axs[j].set_ylim(ylims)
plt.savefig("body_rates_smoothness_zoomed.svg", format='svg', bbox_inches='tight'); plt.close()

# ==============================================================================
# SAVE COMPUTATION TIME STATS
# ==============================================================================
print("Saving computation time statistics...")
with open("computation_time_stats.txt", "w") as f:
    f.write("Computation Time Statistics:\n")
    f.write("==============================\n")
    
    # Master dataset
    m_avg = np.mean(m_comp_time)
    m_med = np.median(m_comp_time)
    m_max = np.max(m_comp_time)
    m_var = np.var(m_comp_time)
    m_top10_avg = np.mean(np.sort(m_comp_time)[-10:]) # Average of 10 highest
    
    f.write(f"{master_core}:\n")
    f.write(f"  Average:     {m_avg:.2f} us\n")
    f.write(f"  Median:      {m_med:.2f} us\n")
    f.write(f"  Max:         {m_max:.2f} us\n")
    f.write(f"  Variance:    {m_var:.2f} us^2\n")
    f.write(f"  Top 10 Avg:  {m_top10_avg:.2f} us\n\n")
    
    # Approximation datasets
    for name, data in approx_data.items():
        a_core = get_core_name(name)
        a_avg = np.mean(data['comp_time'])
        a_med = np.median(data['comp_time'])
        a_max = np.max(data['comp_time'])
        a_var = np.var(data['comp_time'])
        a_top10_avg = np.mean(np.sort(data['comp_time'])[-10:]) # Average of 10 highest
        
        f.write(f"{a_core}:\n")
        f.write(f"  Average:     {a_avg:.2f} us\n")
        f.write(f"  Median:      {a_med:.2f} us\n")
        f.write(f"  Max:         {a_max:.2f} us\n")
        f.write(f"  Variance:    {a_var:.2f} us^2\n")
        f.write(f"  Top 10 Avg:  {a_top10_avg:.2f} us\n\n")

print("All plots generated and saved successfully!")