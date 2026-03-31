import plotly.graph_objects as go
import numpy as np
import os
import torch

class IDX:
    POS = slice(0, 3)    # x, y, z
    ATT = slice(3, 7)    # w, x, y, z (Quaternion)
    VEL = slice(7, 10)   # vx, vy, vz
    OME = slice(10, 13)  # ox, oy, oz
    SIZE = 13

class DroneState:
    def __init__(self, state_tensor):
        # state_tensor is a 1D tensor of size 13 (a single timestep)
        self.pos = state_tensor[IDX.POS]
        self.att = state_tensor[IDX.ATT]
        self.vel = state_tensor[IDX.VEL]
        self.ome = state_tensor[IDX.OME]

class CompStruct:
    def __init__(self, fract_ind, cur_state_tensor, ref_state_tensor):
        # Extract the single float value from the 0D/1D tensor
        self.fract_ind = float(fract_ind.item())
        self.cur_state = DroneState(cur_state_tensor)
        self.ref_state = DroneState(ref_state_tensor)

def load_and_prep_multiple_datasets(filepaths):
    folder_path = "/home/horna/nmpc_workspace/src/fast_nmpc/packages/controller_module/data/"
    
    # Dictionary to keep data from different files separate
    # Format: { "filename.pt": [CompStruct_0, CompStruct_1, ..., CompStruct_N] }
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
        
        # Grab the tensors
        frac_idx_tensor = data["frac_idx"]       # Shape: [N]
        cur_state_tensor = data["cur_state"]     # Shape: [N, STATE_DIM]
        ref_state_tensor = data["ref_state"]     # Shape: [N, STATE_DIM]
        
        # Get N (number of timesteps)
        N = frac_idx_tensor.shape[0]
        
        file_trajectory = []
        
        # Reconstruct the Array of Structs for this specific file
        for i in range(N):
            struct = CompStruct(
                frac_idx_tensor[i], 
                cur_state_tensor[i], 
                ref_state_tensor[i]
            )
            file_trajectory.append(struct)
            
        # Store the reconstructed list under the filename key
        all_datasets[filepath] = file_trajectory

    if not all_datasets:
        raise FileNotFoundError("No valid dataset files were found in the provided list!")
        
    return all_datasets

datasets = load_and_prep_multiple_datasets(["comparison_nmpc.pt", "comparison_simpState.pt"])
print("Datasets loaded...")

filename = list(datasets.keys())[0]
trajectory = datasets[filename]

# 2. Initialize lists to hold our plotting data
x_cur, y_cur, z_cur = [], [], []
x_ref, y_ref, z_ref = [], [], []
error = []

# 3. Extract the data and calculate L1 distance
for step in trajectory:
    # Get current and reference position tensors
    c_pos = step.cur_state.pos
    r_pos = step.ref_state.pos
    
    # Extract X, Y, Z for the actual drone state (.item() converts tensor to float)
    xc, yc, zc = c_pos[0].item(), c_pos[1].item(), c_pos[2].item()
    x_cur.append(xc)
    y_cur.append(yc)
    z_cur.append(zc)
    
    # Extract X, Y, Z for the reference state
    xr, yr, zr = r_pos[0].item(), r_pos[1].item(), r_pos[2].item()
    x_ref.append(xr)
    y_ref.append(yr)
    z_ref.append(zr)
    
    # Calculate Error (L1 or L2 distance)
    err = np.sqrt((xc-xr)**2 + (yc-yr)**2 + (zc-zr)**2)
    error.append(err)
print("Data loaded into arrays and error calculated...")

N = len(x_cur)

# --- Performance Control ---
# We want around 100-150 frames max for a smooth 3D web animation.
# This calculates how many points to skip per frame. 
target_frames = 2000
skip = max(1, N // target_frames) 

fig = go.Figure()

# ---------------------------------------------------------
# 1. STATIC BACKGROUND TRACES (Indices 0 and 1)
# ---------------------------------------------------------
# Trace 0: Actual Trajectory Line (Heatmap)
fig.add_trace(go.Scatter3d(
    x=x_cur, y=y_cur, z=z_cur,
    mode='lines',
    line=dict(color=error, colorscale='Inferno', width=4, showscale=True, colorbar=dict(title="Error (m)", x=0.85)),
    name='Actual Path',
    hoverinfo='none' # Disable hover on the line to make the animation cleaner
))

# Trace 1: Reference Trajectory Line
fig.add_trace(go.Scatter3d(
    x=x_ref, y=y_ref, z=z_ref,
    mode='lines',
    line=dict(color='rgba(20, 20, 20, 0.4)', width=3, dash='solid'),
    name='Reference Path',
    hoverinfo='none'
))

# ---------------------------------------------------------
# 2. ANIMATED MARKERS (Indices 2 and 3)
# These represent the starting positions at t=0
# ---------------------------------------------------------
# Trace 2: Drone Current Position
fig.add_trace(go.Scatter3d(
    x=[x_cur[0]], y=[y_cur[0]], z=[z_cur[0]],
    mode='markers',
    marker=dict(color='red', size=3, symbol='circle', line=dict(color='black', width=1)),
    name='Drone Position'
))

# Trace 3: Reference Target Position
fig.add_trace(go.Scatter3d(
    x=[x_ref[0]], y=[y_ref[0]], z=[z_ref[0]],
    mode='markers',
    marker=dict(color='blue', size=3, symbol='diamond', line=dict(color='black', width=1)),
    name='Reference Target'
))

# ---------------------------------------------------------
# 3. BUILD THE ANIMATION FRAMES
# ---------------------------------------------------------
frames = []
# Create frames skipping by the 'skip' amount
for k in range(0, N, skip):
    frame = go.Frame(
        data=[
            # We explicitly tell Plotly to update Traces 2 and 3
            go.Scatter3d(x=[x_cur[k]], y=[y_cur[k]], z=[z_cur[k]]),
            go.Scatter3d(x=[x_ref[k]], y=[y_ref[k]], z=[z_ref[k]])
        ],
        traces=[2, 3], # Update the markers, leave the lines alone
        name=f'Frame_{k}'
    )
    frames.append(frame)

# Ensure the very last point is always included as the final frame
frames.append(go.Frame(
    data=[
        go.Scatter3d(x=[x_cur[-1]], y=[y_cur[-1]], z=[z_cur[-1]]),
        go.Scatter3d(x=[x_ref[-1]], y=[y_ref[-1]], z=[z_ref[-1]])
    ],
    traces=[2, 3],
    name=f'Frame_{N-1}'
))

fig.frames = frames

# ---------------------------------------------------------
# 4. PLAYER CONTROLS & SLIDER
# ---------------------------------------------------------
# Play / Pause Buttons
updatemenus = [dict(
    type="buttons",
    showactive=False,
    y=0, x=0.05,
    xanchor="left", yanchor="top",
    direction="left",
    pad=dict(t=50, r=10),
    buttons=[
        dict(label="Play",
             method="animate",
             args=[None, dict(frame=dict(duration=50, redraw=True), 
                              transition=dict(duration=0), 
                              fromcurrent=True, mode="immediate")]),
        dict(label="Pause",
             method="animate",
             args=[[None], dict(frame=dict(duration=0, redraw=False), 
                                mode="immediate", transition=dict(duration=0))])
    ]
)]

# Timeline Slider
sliders = [dict(
    y=0, x=0.2,
    active=0,
    xanchor="left", 
    yanchor="top",
    currentvalue=dict(
        font=dict(size=14), 
        prefix="Step: ", 
        visible=True, 
        xanchor="right"),
    transition=dict(duration=0, easing="linear"),
    pad=dict(b=10, t=50),
    # Map the slider steps to our generated frame names
    steps=[dict(args=[[f.name], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))],
                label=str(k * skip if k * skip < N else N-1),
                method="animate") for k, f in enumerate(frames)]
)]

# ---------------------------------------------------------
# 5. LAYOUT & STYLING (From previous step)
# ---------------------------------------------------------
axis_styling = dict(
    showbackground=True, 
    backgroundcolor="rgba(0, 0, 0, 0.3)",
    gridcolor="black", 
    gridwidth=2, 
    zerolinecolor="black", 
    zerolinewidth=2,
    showspikes=True, 
    spikethickness=1, 
    spikecolor='gray'
)

fig.update_layout(
    title="Animated Trajectory Tracking",
    scene=dict(
        xaxis_title='X (m)', yaxis_title='Y (m)', zaxis_title='Z (m)',
        xaxis=axis_styling, yaxis=axis_styling, zaxis=axis_styling,
        aspectmode='data'
    ),
    width=1000, 
    height=800,
    legend=dict(x=0.02, y=0.98, bgcolor="rgba(255, 255, 255, 0.8)", bordercolor="gray", borderwidth=1),
    updatemenus=updatemenus,
    sliders=sliders
)

fig.show()

fig.write_html(
    f"animated_{filename}.html", 
    auto_open=False,              # Automatically pops open in your default web browser once saved
    include_plotlyjs='cdn'       # HIGHLY RECOMMENDED: Keeps the file size tiny (KBs instead of MBs) by loading the Plotly engine from the web
)