import plotly.graph_objects as go
import matplotlib.pyplot as plt
import numpy as np
import os
import torch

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

# Old loading, only supported one folder apth
'''def load_and_prep_multiple_datasets(filepaths):
    folder_path = "/home/horna/nmpc_workspace/src/fast_nmpc/packages/controller_module/data/"
    all_datasets = {}

    for filepath in filepaths:
        full_path = os.path.join(folder_path, filepath)
        if not os.path.exists(full_path):
            print(f"Error: {filepath} not found! Stopping...")
            return
            
        module = torch.jit.load(full_path)
        
        data = {}
        for name, param in module.named_parameters(recurse=False):
            data[name] = param
        for name, buffer in module.named_buffers(recurse=False):
            data[name] = buffer
        
        try:
            cur_state_tensor = data["cur_state"]
            ref_state_tensor = data["ref_state"]
            low_t_tensor = data["low_thrust_flag"]
            high_t_tensor = data["high_thrust_flag"]
            high_r_tensor = data.get("body_rates_flag", data.get("nody_rates_flag"))
            
            comput_time_tensor = data["comput_time"]
            b_rates_out_tensor = data.get("b_rates_out", data.get("body_rates_out"))
            thrust_out_tensor = data["thrust_out"]
                
        except KeyError as e:
            print(f"\n[!] Error loading '{filepath}'. Available keys: {list(data.keys())}")
            raise e
            
        N = cur_state_tensor.shape[0]
        file_trajectory = []
        
        for i in range(N):
            struct = CompStruct(
                cur_state_tensor[i], ref_state_tensor[i],
                low_t_tensor[i], high_t_tensor[i], high_r_tensor[i],
                comput_time_tensor[i], b_rates_out_tensor[i], thrust_out_tensor[i]
            )
            file_trajectory.append(struct)
            
        all_datasets[filepath] = file_trajectory

    if not all_datasets:
        raise FileNotFoundError("No valid dataset files found!")
        
    return all_datasets
    
    
    
def get_core_name(filename):
    parts = filename.split('_')
    if len(parts) > 2:
        core = parts[2]
        return "NMPC" if core.lower() == "nmpc" else core
    return filename'''



def load_and_prep_multiple_datasets(filepaths):
    default_folder_path = "/home/horna/nmpc_workspace/src/fast_nmpc/packages/controller_module/data/"
    all_datasets = {}

    for filepath in filepaths:
        # Expand the tilde (~) if it exists in the path
        expanded_path = os.path.expanduser(filepath)
        
        # If the path has directory separators, treat it as a specific path.
        # Otherwise, assume it's just a filename in the default folder.
        if os.path.dirname(expanded_path):
            full_path = expanded_path
        else:
            full_path = os.path.join(default_folder_path, expanded_path)
            
        if not os.path.exists(full_path):
            print(f"Warning: {full_path} not found! Skipping...")
            continue
            
        module = torch.jit.load(full_path)
        
        data = {}
        for name, param in module.named_parameters(recurse=False):
            data[name] = param
        for name, buffer in module.named_buffers(recurse=False):
            data[name] = buffer
        
        try:
            cur_state_tensor = data["cur_state"]
            ref_state_tensor = data["ref_state"]
            low_t_tensor = data["low_thrust_flag"]
            high_t_tensor = data["high_thrust_flag"]
            high_r_tensor = data.get("body_rates_flag", data.get("nody_rates_flag"))
            
            comput_time_tensor = data["comput_time"]
            b_rates_out_tensor = data.get("b_rates_out", data.get("body_rates_out"))
            thrust_out_tensor = data["thrust_out"]
                
        except KeyError as e:
            print(f"\n[!] Error loading '{full_path}'. Available keys: {list(data.keys())}")
            raise e
            
        N = cur_state_tensor.shape[0]
        file_trajectory = []
        
        for i in range(N):
            struct = CompStruct(
                cur_state_tensor[i], ref_state_tensor[i],
                low_t_tensor[i], high_t_tensor[i], high_r_tensor[i],
                comput_time_tensor[i], b_rates_out_tensor[i], thrust_out_tensor[i]
            )
            file_trajectory.append(struct)
            
        all_datasets[filepath] = file_trajectory

    if not all_datasets:
        raise FileNotFoundError("No valid dataset files found!")
        
    return all_datasets




def get_core_name(filepath):
    # Extract just the filename from the path so splitting works correctly
    filename = os.path.basename(filepath)
    parts = filename.split('_')
    if len(parts) > 2:
        core = parts[2]
        return "NMPC" if core.lower() == "nmpc" else core
    return filename

# ==============================================================================
# CONFIGURATION
# ==============================================================================
MAX_ERROR_THRESHOLD = 1.0

ARROW_INTERVAL_3D = 40  
ARROW_INTERVAL_2D = 80  
ARROW_SIZE_3D = 0.2
ARROW_SCALE_2D = 50     

HOVER_THRESHOLD = 0.0005
HOVER_MAX_GAP = 1000            
HOVER_FORCE_START_STEPS = 1000  
HOVER_PAD_STEPS_START = 150
HOVER_PAD_STEPS_END = 300

# --- METRIC SMOOTHING CONFIGS ---
COMP_MEDIAN_WINDOW = 55

SMOOTH_ERROR = True
ERROR_MEDIAN_WINDOW = 5

SMOOTH_THRUST = True
THRUST_MEDIAN_WINDOW = 11

SMOOTH_BRATES = True
BRATES_MEDIAN_WINDOW = 11
# --------------------------------

MARKER_SIZE_3D = 1      
MARKER_SIZE_2D = 30     

COLORS_2D = ['red', 'green', 'orange', 'purple']
COLOR_LOW_T = 'cyan'
COLOR_HIGH_T = 'red'
COLOR_HIGH_R = 'orange'

file_list = ["compGazebo_1_nmpc_4g.pt", "compGazebo_1_simpState_4g.pt", "~/python_wsc/nn_project/helpers/compGazebo_1_simpStateBag_Xg.pt"]

# ==============================================================================
# DATA EXTRACTION & MATCHING
# ==============================================================================
def calculate_moving_mask(x_ref, y_ref, z_ref, threshold, window=5, max_gap=HOVER_MAX_GAP, force_start=HOVER_FORCE_START_STEPS):
    u = np.gradient(np.array(x_ref))
    v = np.gradient(np.array(y_ref))
    w = np.gradient(np.array(z_ref))
    
    speed = np.sqrt(u**2 + v**2 + w**2)
    smoothed_speed = np.convolve(speed, np.ones(window)/window, mode='same')
    
    moving = smoothed_speed >= threshold
    moving[:force_start] = False
    
    is_hovering = ~moving
    gap_start = -1
    
    for i in range(len(is_hovering)):
        if not is_hovering[i]:  
            if gap_start == -1:
                gap_start = i
        else:  
            if gap_start != -1:
                gap_length = i - gap_start
                if gap_length <= max_gap:
                    is_hovering[gap_start:i] = True 
                gap_start = -1
                
    return ~is_hovering

def format_ranges(indices):
    if len(indices) == 0:
        return "none"
    
    ranges = []
    start = indices[0]
    prev = indices[0]
    
    for idx in indices[1:]:
        if idx == prev + 1:
            prev = idx
        else:
            if start == prev:
                ranges.append(str(start))
            else:
                ranges.append(f"{start}-{prev}")
            start = idx
            prev = idx
            
    if start == prev:
        ranges.append(str(start))
    else:
        ranges.append(f"{start}-{prev}")
        
    return ", ".join(ranges)

datasets = load_and_prep_multiple_datasets(file_list)
print("Datasets loaded...")

filenames = list(datasets.keys())
master_name = filenames[0]
master_trajectory = datasets[master_name]
master_core = get_core_name(master_name)

# Extract Master
m_x_cur, m_y_cur, m_z_cur = [], [], []
m_x_ref, m_y_ref, m_z_ref = [], [], []
m_lt, m_ht, m_hr = [], [], []
m_comp_time, m_b_rates, m_thrust = [], [], []
master_error = [] # Error to Reference Trajectory

for step in master_trajectory:
    c_pos = step.cur_state.pos
    r_pos = step.ref_state.pos
    
    xc, yc, zc = c_pos[0].item(), c_pos[1].item(), c_pos[2].item()
    xr, yr, zr = r_pos[0].item(), r_pos[1].item(), r_pos[2].item()
    
    m_x_cur.append(xc); m_y_cur.append(yc); m_z_cur.append(zc)
    m_x_ref.append(xr); m_y_ref.append(yr); m_z_ref.append(zr)
    
    master_error.append(np.sqrt((xc-xr)**2 + (yc-yr)**2 + (zc-zr)**2))
    
    m_lt.append(step.low_t); m_ht.append(step.high_t); m_hr.append(step.high_r)
    m_comp_time.append(step.comput_time)
    m_b_rates.append(step.b_rates_out)
    m_thrust.append(step.thrust_out)

m_x_arr, m_y_arr, m_z_arr = np.array(m_x_cur), np.array(m_y_cur), np.array(m_z_cur)
m_comp_time, m_b_rates, m_thrust = np.array(m_comp_time), np.array(m_b_rates), np.array(m_thrust)

m_lt_idx = np.where(np.array(m_lt, dtype=bool))[0]
m_ht_idx = np.where(np.array(m_ht, dtype=bool))[0]
m_hr_idx = np.where(np.array(m_hr, dtype=bool))[0]

m_thrust_diff = np.gradient(m_thrust)
m_b_rates_diff = np.gradient(m_b_rates, axis=0)

m_u, m_v, m_w = np.gradient(m_x_arr), np.gradient(m_y_arr), np.gradient(m_z_arr)
m_norm = np.sqrt(m_u**2 + m_v**2 + m_w**2) + 1e-8 
m_u, m_v, m_w = m_u/m_norm, m_v/m_norm, m_w/m_norm

# Calculate smoothed moving mask for Master
m_moving = calculate_moving_mask(m_x_ref, m_y_ref, m_z_ref, HOVER_THRESHOLD)

# Extract and synchronize Approximations
m_ref_pts = np.column_stack((m_x_ref, m_y_ref, m_z_ref))
m_cur_pts = np.column_stack((m_x_cur, m_y_cur, m_z_cur))

approx_data = {}
for name in filenames[1:]:
    traj = datasets[name]
    a_x, a_y, a_z = [], [], []
    a_r_x, a_r_y, a_r_z = [], [], [] 
    a_lt, a_ht, a_hr = [], [], []
    a_comp_time, a_b_rates, a_thrust = [], [], []
    a_error_to_master = []
    a_error_to_ref = []
    
    for step in traj:
        c_pos = step.cur_state.pos
        xc, yc, zc = c_pos[0].item(), c_pos[1].item(), c_pos[2].item()
        
        r_pos = step.ref_state.pos
        xr, yr, zr = r_pos[0].item(), r_pos[1].item(), r_pos[2].item()
        
        a_r_x.append(xr); a_r_y.append(yr); a_r_z.append(zr)
        a_ref_pt = np.array([xr, yr, zr])
        
        dists = np.linalg.norm(m_ref_pts - a_ref_pt, axis=1)
        closest_idx = np.argmin(dists)
        mx, my, mz = m_cur_pts[closest_idx]
        
        a_x.append(xc); a_y.append(yc); a_z.append(zc)
        a_error_to_master.append(np.sqrt((xc-mx)**2 + (yc-my)**2 + (zc-mz)**2))
        a_error_to_ref.append(np.sqrt((xc-xr)**2 + (yc-yr)**2 + (zc-zr)**2))
        
        a_lt.append(step.low_t); a_ht.append(step.high_t); a_hr.append(step.high_r)
        a_comp_time.append(step.comput_time)
        a_b_rates.append(step.b_rates_out)
        a_thrust.append(step.thrust_out)
        
    a_x_arr, a_y_arr, a_z_arr = np.array(a_x), np.array(a_y), np.array(a_z)
    a_comp_time, a_b_rates, a_thrust = np.array(a_comp_time), np.array(a_b_rates), np.array(a_thrust)
    a_r_pts = np.column_stack((a_r_x, a_r_y, a_r_z)) 
    
    a_thrust_diff = np.gradient(a_thrust)
    a_b_rates_diff = np.gradient(a_b_rates, axis=0)
    
    a_u, a_v, a_w = np.gradient(a_x_arr), np.gradient(a_y_arr), np.gradient(a_z_arr)
    a_norm = np.sqrt(a_u**2 + a_v**2 + a_w**2) + 1e-8
    a_u, a_v, a_w = a_u/a_norm, a_v/a_norm, a_w/a_norm
    
    a_moving = calculate_moving_mask(a_r_x, a_r_y, a_r_z, HOVER_THRESHOLD)
        
    approx_data[name] = {
        'x': a_x_arr, 'y': a_y_arr, 'z': a_z_arr, 
        'error_to_master': a_error_to_master, 'error_to_ref': a_error_to_ref,
        'u': a_u, 'v': a_v, 'w': a_w, 'moving': a_moving,
        'lt_idx': np.where(np.array(a_lt, dtype=bool))[0],
        'ht_idx': np.where(np.array(a_ht, dtype=bool))[0],
        'hr_idx': np.where(np.array(a_hr, dtype=bool))[0],
        'comp_time': a_comp_time, 'thrust_diff': a_thrust_diff, 'b_rates_diff': a_b_rates_diff,
        'r_pts': a_r_pts
    }

print("Data matched via reference spatial distance and errors calculated...")

# ==============================================================================
# HOVER / NON-MOVING INDICES PRINT
# ==============================================================================
print("\n=== Hover / Non-Moving Indices ===")

m_hover_idx = np.where(~m_moving)[0]
print(f"{master_name} -> idxs: {format_ranges(m_hover_idx)} are non moving")

for name, data in approx_data.items():
    a_hover_idx = np.where(~data['moving'])[0]
    print(f"{name} -> idxs: {format_ranges(a_hover_idx)} are non moving")

print("==================================\n")

# ==============================================================================
# 3D PLOTTING (Plotly)
# ==============================================================================
def apply_hover_mask(arr, mask):
    arr_masked = np.array(arr, dtype=float).copy()
    arr_masked[~mask] = np.nan
    return arr_masked

def get_padded_mask(moving_mask, pad_start=HOVER_PAD_STEPS_START, pad_end=HOVER_PAD_STEPS_END):
    padded_mask = np.zeros_like(moving_mask, dtype=bool)
    moving_indices = np.where(moving_mask)[0]
    if len(moving_indices) > 0:
        first = moving_indices[0]
        last = moving_indices[-1]
        start_idx = max(0, first - pad_start)
        end_idx = min(len(moving_mask), last + pad_end)
        padded_mask[start_idx:end_idx] = True
    return padded_mask

m_moving_padded = get_padded_mask(m_moving)

fig = go.Figure()

fig.add_trace(go.Scatter3d(
    x=apply_hover_mask(m_x_ref, m_moving_padded), 
    y=apply_hover_mask(m_y_ref, m_moving_padded), 
    z=apply_hover_mask(m_z_ref, m_moving_padded),
    mode='lines',
    line=dict(color='rgba(102,255,0,1)', width=2, dash='solid'),
    name='Reference Trajectory'
))

fig.add_trace(go.Scatter3d(
    x=apply_hover_mask(m_x_arr, m_moving_padded), 
    y=apply_hover_mask(m_y_arr, m_moving_padded), 
    z=apply_hover_mask(m_z_arr, m_moving_padded),
    mode='lines',
    line=dict(
        color=apply_hover_mask(master_error, m_moving_padded),    
        colorscale="Inferno",  
        width=4,               
        showscale=True,
        cmin=0, cmax=MAX_ERROR_THRESHOLD,      
        colorbar=dict(title=f"Err: {master_core} to Ref", x=1.0, thickness=15) 
    ),
    showlegend=False, 
    name=f'{master_core}'
))

fig.add_trace(go.Scatter3d(
    x=[None], y=[None], z=[None],
    mode='lines',
    line=dict(color='blue', width=4),
    showlegend=True,
    name=f'{master_core}'
))

m_idx_3d = np.arange(0, len(m_x_arr), ARROW_INTERVAL_3D)
m_idx_3d = m_idx_3d[m_moving_padded[m_idx_3d]]  

if len(m_idx_3d) > 0:
    fig.add_trace(go.Cone(
        x=m_x_arr[m_idx_3d], y=m_y_arr[m_idx_3d], z=m_z_arr[m_idx_3d],
        u=m_u[m_idx_3d], v=m_v[m_idx_3d], w=m_w[m_idx_3d],
        sizemode="raw", sizeref=ARROW_SIZE_3D, anchor="tail",
        colorscale=[[0, 'blue'], [1, 'blue']], 
        showscale=False, hoverinfo='skip', showlegend=False
    ))

def plot_violations_3d(fig, x, y, z, lt_idx, ht_idx, hr_idx, mask):
    lt = lt_idx[mask[lt_idx]] if len(lt_idx) > 0 else []
    ht = ht_idx[mask[ht_idx]] if len(ht_idx) > 0 else []
    hr = hr_idx[mask[hr_idx]] if len(hr_idx) > 0 else []
    
    if len(lt) > 0:
        fig.add_trace(go.Scatter3d(x=x[lt], y=y[lt], z=z[lt], mode='markers',
            marker=dict(symbol='square', size=MARKER_SIZE_3D, color=COLOR_LOW_T, line=dict(color='black', width=1)),
            showlegend=False, hoverinfo='skip'))
    if len(ht) > 0:
        fig.add_trace(go.Scatter3d(x=x[ht], y=y[ht], z=z[ht], mode='markers',
            marker=dict(symbol='square', size=MARKER_SIZE_3D, color=COLOR_HIGH_T, line=dict(color='black', width=1)),
            showlegend=False, hoverinfo='skip'))
    if len(hr) > 0:
        fig.add_trace(go.Scatter3d(x=x[hr], y=y[hr], z=z[hr], mode='markers',
            marker=dict(symbol='square', size=MARKER_SIZE_3D, color=COLOR_HIGH_R, line=dict(color='black', width=1)),
            showlegend=False, hoverinfo='skip'))

plot_violations_3d(fig, m_x_arr, m_y_arr, m_z_arr, m_lt_idx, m_ht_idx, m_hr_idx, m_moving_padded)

for i, (name, data) in enumerate(approx_data.items()):
    approx_core = get_core_name(name)
    cone_color = COLORS_2D[i % len(COLORS_2D)] 
    colorbar_x_pos = 1.2 + (i * 0.2)
    a_moving_padded = get_padded_mask(data['moving'])
    
    # 3D trace Error mapping is approximation relative to Master
    fig.add_trace(go.Scatter3d(
        x=apply_hover_mask(data['x'], a_moving_padded), 
        y=apply_hover_mask(data['y'], a_moving_padded), 
        z=apply_hover_mask(data['z'], a_moving_padded),
        mode='lines',
        line=dict(
            color=apply_hover_mask(data['error_to_master'], a_moving_padded),    
            colorscale="Inferno",  
            width=4,               
            showscale=True,
            cmin=0, cmax=MAX_ERROR_THRESHOLD,      
            colorbar=dict(title=f"Err: {approx_core} to {master_core}", x=colorbar_x_pos, thickness=15) 
        ),
        showlegend=False, 
        name=f'{approx_core}'
    ))
    
    fig.add_trace(go.Scatter3d(
        x=[None], y=[None], z=[None],
        mode='lines',
        line=dict(color=cone_color, width=4),
        showlegend=True,
        name=f'{approx_core}'
    ))
    
    plot_violations_3d(fig, data['x'], data['y'], data['z'], data['lt_idx'], data['ht_idx'], data['hr_idx'], a_moving_padded)
    
    a_idx_3d = np.arange(0, len(data['x']), ARROW_INTERVAL_3D)
    a_idx_3d = a_idx_3d[a_moving_padded[a_idx_3d]]

    if len(a_idx_3d) > 0:
        fig.add_trace(go.Cone(
            x=data['x'][a_idx_3d], y=data['y'][a_idx_3d], z=data['z'][a_idx_3d],
            u=data['u'][a_idx_3d], v=data['v'][a_idx_3d], w=data['w'][a_idx_3d],
            sizemode="raw", sizeref=ARROW_SIZE_3D, anchor="tail",
            colorscale=[[0, cone_color], [1, cone_color]], 
            showscale=False, hoverinfo='skip', showlegend=False
        ))

flag_types = [
    ('Viol: Low Thrust', COLOR_LOW_T),
    ('Viol: High Thrust', COLOR_HIGH_T),
    ('Viol: High Rates', COLOR_HIGH_R)
]
for flag_name, flag_color in flag_types:
    fig.add_trace(go.Scatter3d(
        x=[None], y=[None], z=[None],
        mode='markers',
        marker=dict(symbol='square', size=MARKER_SIZE_3D, color=flag_color, line=dict(color='black', width=1)),
        showlegend=True,
        name=flag_name
    ))

axis_styling = dict(
    showbackground=True, backgroundcolor="rgba(0, 0, 0, 0.3)", 
    gridcolor="black", gridwidth=2,
    zerolinecolor="black", zerolinewidth=2,
    showspikes=True, spikethickness=1, spikecolor='gray'
)

fig.update_layout(
    title=f"Trajectory Tracking & Approximation Error (Clamped at {MAX_ERROR_THRESHOLD}m)",
    scene=dict(
        xaxis_title='X (m)', yaxis_title='Y (m)', zaxis_title='Z (m)',
        xaxis=axis_styling, yaxis=axis_styling, zaxis=axis_styling,
        aspectmode='data' 
    ),
    width=1800, height=800,
    legend=dict(
        x=0.02, y=0.98,
        bgcolor="rgba(255, 255, 255, 0.8)",
        bordercolor="gray", borderwidth=1,
        itemsizing='constant'
    )
)

fig.write_html("trajectory_comparison.html", auto_open=False, include_plotlyjs='cdn')

# ==============================================================================
# 2D PLOTTING (Matplotlib)
# ==============================================================================
print("Generating 2D top-down vector graphic...")

plt.figure(figsize=(10, 8))

plt.plot(apply_hover_mask(m_x_ref, m_moving_padded), apply_hover_mask(m_y_ref, m_moving_padded), label='Reference', color='gray', linestyle='--', linewidth=2)
plt.plot(apply_hover_mask(m_x_arr, m_moving_padded), apply_hover_mask(m_y_arr, m_moving_padded), label=f'{master_core}', color='blue', linewidth=2)

m_idx_2d = np.arange(0, len(m_x_arr), ARROW_INTERVAL_2D)
m_idx_2d = m_idx_2d[m_moving_padded[m_idx_2d]]

if len(m_idx_2d) > 0:
    plt.quiver(m_x_arr[m_idx_2d], m_y_arr[m_idx_2d], m_u[m_idx_2d], m_v[m_idx_2d], color='blue', scale=ARROW_SCALE_2D, alpha=0.8, width=0.004, pivot='tail')

def plot_violations_2d(x, y, lt_idx, ht_idx, hr_idx, mask):
    lt = lt_idx[mask[lt_idx]] if len(lt_idx) > 0 else []
    ht = ht_idx[mask[ht_idx]] if len(ht_idx) > 0 else []
    hr = hr_idx[mask[hr_idx]] if len(hr_idx) > 0 else []
    
    if len(lt) > 0: plt.scatter(x[lt], y[lt], c=COLOR_LOW_T, marker='s', s=MARKER_SIZE_2D, edgecolors='black', zorder=5)
    if len(ht) > 0: plt.scatter(x[ht], y[ht], c=COLOR_HIGH_T, marker='s', s=MARKER_SIZE_2D, edgecolors='black', zorder=5)
    if len(hr) > 0: plt.scatter(x[hr], y[hr], c=COLOR_HIGH_R, marker='s', s=MARKER_SIZE_2D, edgecolors='black', zorder=5)

plot_violations_2d(m_x_arr, m_y_arr, m_lt_idx, m_ht_idx, m_hr_idx, m_moving_padded)

for i, (name, data) in enumerate(approx_data.items()):
    c = COLORS_2D[i % len(COLORS_2D)]
    approx_core = get_core_name(name)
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
    """Calculates a rolling median, shrinking the window at edges to prevent artificial spikes."""
    if window % 2 == 0: 
        window += 1  
        
    pad = window // 2
    n = len(data)
    result = np.zeros_like(data)
    
    for i in range(n):
        start = max(0, i - pad)
        end = min(n, i + pad + 1)
        result[i] = np.median(data[start:end])
        
    return result

# ==============================================================================
# PERFORMANCE METRICS PLOTTING (ALIGNED TO MASTER X-AXIS)
# ==============================================================================
print("Generating aligned performance and smoothness metrics...")

m_moving_indices = np.where(m_moving)[0]
if len(m_moving_indices) > 0:
    m_first = m_moving_indices[0]
    m_last = m_moving_indices[-1]
    m_start_move = max(0, m_first - HOVER_PAD_STEPS_START)
    m_end_move = min(len(m_moving), m_last + HOVER_PAD_STEPS_END)
else:
    m_first, m_last = 0, len(m_moving)
    m_start_move, m_end_move = 0, len(m_moving)

m_x_axis = np.arange(m_start_move, m_end_move)

aligned_approx_data = {}
for name, data in approx_data.items():
    a_moving_indices = np.where(data['moving'])[0]
    if len(a_moving_indices) > 0:
        a_first = a_moving_indices[0]
        a_last = a_moving_indices[-1]
    else:
        a_first, a_last = 0, len(data['moving']) - 1

    a_comp, a_thrust, a_b_rates = [], [], []
    a_error_to_master, a_error_to_ref = [], []
    
    for m_idx in m_x_axis:
        if m_idx < m_first:
            offset = m_first - m_idx
            a_idx = a_first - offset
        elif m_idx > m_last:
            offset = m_idx - m_last
            a_idx = a_last + offset
        else:
            m_ref = m_ref_pts[m_idx]
            dists = np.linalg.norm(data['r_pts'] - m_ref, axis=1)
            a_idx = np.argmin(dists)
            
        if 0 <= a_idx < len(data['comp_time']):
            a_comp.append(data['comp_time'][a_idx])
            a_thrust.append(data['thrust_diff'][a_idx])
            a_b_rates.append(data['b_rates_diff'][a_idx])
            a_error_to_master.append(data['error_to_master'][a_idx])
            a_error_to_ref.append(data['error_to_ref'][a_idx])
        else:
            a_comp.append(np.nan)
            a_thrust.append(np.nan)
            a_b_rates.append([np.nan, np.nan, np.nan])
            a_error_to_master.append(np.nan)
            a_error_to_ref.append(np.nan)
        
    aligned_approx_data[name] = {
        'comp': np.array(a_comp),
        'thrust': np.array(a_thrust),
        'b_rates': np.array(a_b_rates),
        'error_to_master': np.array(a_error_to_master),
        'error_to_ref': np.array(a_error_to_ref)
    }

# GRAPH 1: Computation Time
plt.figure(figsize=(10, 4))
m_comp_slice = m_comp_time[m_start_move:m_end_move]
m_comp_filtered = moving_median(m_comp_slice, COMP_MEDIAN_WINDOW)
plt.plot(m_x_axis, m_comp_filtered, label=master_core, color='blue', linewidth=1.5, alpha=0.9)

for i, (name, aligned_data) in enumerate(aligned_approx_data.items()):
    c = COLORS_2D[i % len(COLORS_2D)]
    valid = ~np.isnan(aligned_data['comp'])
    if np.any(valid):
        a_comp_filtered = moving_median(aligned_data['comp'][valid], COMP_MEDIAN_WINDOW)
        plt.plot(m_x_axis[valid], a_comp_filtered, label=get_core_name(name), color=c, linewidth=1.5, alpha=0.9)

plt.title(f'Computation Time (Median Filtered, Window={COMP_MEDIAN_WINDOW})')
plt.xlabel('Master Step Index')
plt.ylabel('Time (\u03BCs)')
plt.legend(loc='best')
plt.grid(True, linestyle=':', alpha=0.7)
plt.savefig("computation_time.svg", format='svg', bbox_inches='tight')

# ==============================================================================
# GRAPH 2: Errors
# ==============================================================================
# ==============================================================================
# GRAPH 2: Errors
# ==============================================================================
title_suffix_err = f'{" (Median Filtered, Window=" + str(ERROR_MEDIAN_WINDOW) + ")" if SMOOTH_ERROR else ""}'

# 2A: Error to Master
plt.figure(figsize=(10, 4))
for i, (name, aligned_data) in enumerate(aligned_approx_data.items()):
    c = COLORS_2D[i % len(COLORS_2D)]
    valid = ~np.isnan(aligned_data['error_to_master'])
    if np.any(valid):
        a_err = aligned_data['error_to_master'][valid]
        if SMOOTH_ERROR:
            a_err = moving_median(a_err, ERROR_MEDIAN_WINDOW)
            
        # Calculate AUC and append it to the label
        auc_val = np.trapezoid(a_err, x=m_x_axis[valid])
        plt.plot(m_x_axis[valid], a_err, label=f'{get_core_name(name)} (AUC: {auc_val:.2f})', color=c, linewidth=1.5, alpha=0.9)

plt.title(f'Approximation Error Relative to {master_core}{title_suffix_err}')
plt.xlabel('Master Step Index')
plt.ylabel('Error (m)')
plt.legend(loc='best')
plt.grid(True, linestyle=':', alpha=0.7)
plt.savefig("tracking_error_to_master.svg", format='svg', bbox_inches='tight')

# 2B: Error to Reference Trajectory
plt.figure(figsize=(10, 4))
m_error_slice = np.array(master_error)[m_start_move:m_end_move]
if SMOOTH_ERROR:
    m_error_slice = moving_median(m_error_slice, ERROR_MEDIAN_WINDOW)

# Calculate AUC for the Master trajectory and append it to the label
m_auc_val = np.trapezoid(m_error_slice, x=m_x_axis)
plt.plot(m_x_axis, m_error_slice, label=f'{master_core} (AUC: {m_auc_val:.2f})', color='blue', linewidth=1.5, alpha=0.9)

for i, (name, aligned_data) in enumerate(aligned_approx_data.items()):
    c = COLORS_2D[i % len(COLORS_2D)]
    valid = ~np.isnan(aligned_data['error_to_ref'])
    if np.any(valid):
        a_err = aligned_data['error_to_ref'][valid]
        if SMOOTH_ERROR:
            a_err = moving_median(a_err, ERROR_MEDIAN_WINDOW)
            
        # Calculate AUC for Approximations and append to the label
        auc_val = np.trapezoid(a_err, x=m_x_axis[valid])
        plt.plot(m_x_axis[valid], a_err, label=f'{get_core_name(name)} (AUC: {auc_val:.2f})', color=c, linewidth=1.5, alpha=0.9)

plt.title(f'Tracking Error Relative to True Reference Trajectory{title_suffix_err}')
plt.xlabel('Master Step Index')
plt.ylabel('Error (m)')
plt.legend(loc='best')
plt.grid(True, linestyle=':', alpha=0.7)
plt.savefig("tracking_error_to_ref.svg", format='svg', bbox_inches='tight')

def get_robust_ylim(data_list, pct=99.5, margin=0.25):
    all_data = np.concatenate([d[~np.isnan(d)] for d in data_list if len(d[~np.isnan(d)]) > 0])
    if len(all_data) == 0: 
        return None
    abs_data = np.abs(all_data)
    max_normal = np.percentile(abs_data, pct)
    if max_normal < 1e-4: 
        max_normal = 1e-4
    limit = max_normal * (1.0 + margin)
    return -limit, limit

# GRAPH 3: Thrust Smoothness
plt.figure(figsize=(10, 4))
all_thrust_data = []

m_thrust_slice = m_thrust_diff[m_start_move:m_end_move]
if SMOOTH_THRUST:
    m_thrust_slice = moving_median(m_thrust_slice, THRUST_MEDIAN_WINDOW)

plt.plot(m_x_axis, m_thrust_slice, label=master_core, color='blue', linewidth=1.0, alpha=0.8)
all_thrust_data.append(m_thrust_slice)

for i, (name, aligned_data) in enumerate(aligned_approx_data.items()):
    c = COLORS_2D[i % len(COLORS_2D)]
    valid = ~np.isnan(aligned_data['thrust'])
    if np.any(valid):
        a_thr = aligned_data['thrust'][valid]
        if SMOOTH_THRUST:
            a_thr = moving_median(a_thr, THRUST_MEDIAN_WINDOW)
            
        plt.plot(m_x_axis[valid], a_thr, label=get_core_name(name), color=c, linewidth=1.0, alpha=0.8)
        all_thrust_data.append(a_thr)

title_thr = f'Thrust Output Smoothness{" (Median Filtered)" if SMOOTH_THRUST else ""}'
plt.xlabel('Master Step Index')
plt.ylabel('d(Thrust) / dt')
plt.legend(loc='upper right', bbox_to_anchor=(0.99, 0.99))
plt.grid(True, linestyle=':', alpha=0.7)

plt.title(title_thr + ' (Full Scale)')
plt.savefig("thrust_smoothness_full.svg", format='svg', bbox_inches='tight')

ylims = get_robust_ylim(all_thrust_data)
if ylims: plt.ylim(ylims)
plt.title(title_thr + ' (Zoomed / Outliers Ignored)')
plt.savefig("thrust_smoothness_zoomed.svg", format='svg', bbox_inches='tight')
plt.close()

# GRAPH 4: Body Rates Smoothness
fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
labels = ['X (Roll)', 'Y (Pitch)', 'Z (Yaw)']
all_brates_data = [[], [], []]

for j in range(3):
    m_br_slice = m_b_rates_diff[m_start_move:m_end_move, j]
    if SMOOTH_BRATES:
        m_br_slice = moving_median(m_br_slice, BRATES_MEDIAN_WINDOW)
        
    axs[j].plot(m_x_axis, m_br_slice, label=master_core if j==0 else "", color='blue', linewidth=1.0, alpha=0.8)
    all_brates_data[j].append(m_br_slice)
    
for i, (name, aligned_data) in enumerate(aligned_approx_data.items()):
    c = COLORS_2D[i % len(COLORS_2D)]
    core_name = get_core_name(name)
    valid = ~np.isnan(aligned_data['b_rates'][:, 0]) 
    
    if np.any(valid):
        for j in range(3):
            a_br_slice = aligned_data['b_rates'][valid, j]
            if SMOOTH_BRATES:
                a_br_slice = moving_median(a_br_slice, BRATES_MEDIAN_WINDOW)
                
            axs[j].plot(m_x_axis[valid], a_br_slice, label=core_name if j==0 else "", color=c, linewidth=1.0, alpha=0.8)
            all_brates_data[j].append(a_br_slice)

for j in range(3):
    axs[j].set_ylabel(f"d({labels[j]}) / dt")
    axs[j].grid(True, linestyle=':', alpha=0.7)

axs[2].set_xlabel("Master Step Index")
fig.legend(loc='upper right', bbox_to_anchor=(0.98, 0.98))
plt.tight_layout()

title_br = f"Body Rates Output Smoothness{' (Median Filtered)' if SMOOTH_BRATES else ''}"

axs[0].set_title(title_br + " (Full Scale)")
plt.savefig("body_rates_smoothness_full.svg", format='svg', bbox_inches='tight')

axs[0].set_title(title_br + " (Zoomed / Outliers Ignored)")
for j in range(3):
    ylims = get_robust_ylim(all_brates_data[j])
    if ylims: axs[j].set_ylim(ylims)
    
plt.savefig("body_rates_smoothness_zoomed.svg", format='svg', bbox_inches='tight')
plt.close()

print("All plots generated and saved successfully!")