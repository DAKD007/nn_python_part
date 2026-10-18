import os
import random
import torch

# ===============================
#  CONSTANTS & CONFIG
# ===============================
class IDX:
    POS = slice(0, 3)    # Position
    ATT = slice(3, 7)    # w, x, y, z (Quaternion Attitude/Rotation)
    VEL = slice(7, 10)   # Velocity
    OME = slice(10, 13)  # Body Rates (Omega)
    SIZE = 13

CONFIG = {
    "data_folder": "/home/horna/nmpc_workspace/src/fast_nmpc/packages/controller_module/data/",
    "train_files": [
        "dataset_DAgger_1_2g.pt", "dataset_DAgger_1_3g.pt", "dataset_DAgger_1_4g.pt",
        "dataset_DAgger_2_2g.pt", "dataset_DAgger_2_3g.pt", "dataset_DAgger_2_4g.pt",
        "dataset_DAgger_3_2g.pt", "dataset_DAgger_3_3g.pt", "dataset_DAgger_3_4g.pt",
        "dataset_DAgger_4_2g.pt", "dataset_DAgger_4_3g.pt", "dataset_DAgger_4_4g.pt",
        "dataset_DAgger_5_2g.pt", "dataset_DAgger_5_3g.pt", "dataset_DAgger_5_4g.pt",
        "dataset_DAgger_6_2g.pt", "dataset_DAgger_6_3g.pt", "dataset_DAgger_6_4g.pt",
        "dataset_DAgger_7_2g.pt", "dataset_DAgger_7_3g.pt", "dataset_DAgger_7_4g.pt"
    ],
    "val_files": [
        "valset_DAgger_2g.pt", "valset_DAgger_3g.pt", "valset_DAgger_4g.pt"
    ]
}

# ===============================
#  DATA LOADER
# ===============================
def load_raw_data(filepaths, folder_path):
    all_states, all_trajs_abs = [], []
    
    for filepath in filepaths:
        full_path = os.path.join(folder_path, filepath)
        if not os.path.exists(full_path):
            print(f"Warning: {filepath} not found! Skipping...")
            continue
            
        module = torch.jit.load(full_path)
        data = {}
        for name, param in module.named_parameters(recurse=False):
            data[name] = param
        for name, buffer in module.named_buffers(recurse=False):
            data[name] = buffer
        
        all_states.append(data["cur_state"].float())
        all_trajs_abs.append(data["trajectory"].float())

    if not all_states:
        raise FileNotFoundError("No valid dataset files were found!")

    states = torch.cat(all_states, dim=0)
    trajs_abs = torch.cat(all_trajs_abs, dim=0)
    return states, trajs_abs

# ===============================
#  DIAGNOSTIC PRINTING
# ===============================
def print_random_samples(name, states, trajs, num_samples=10):
    total_samples = states.shape[0]
    horizon_len = trajs.shape[1]
    
    print(f"\n=======================================================")
    print(f"--- 10 RANDOM SAMPLES: {name.upper()} DATASET ---")
    print(f"=======================================================")
    
    random_indices = random.sample(range(total_samples), num_samples)
    
    for i, idx in enumerate(random_indices, 1):
        # Extract raw body rates (indices 10, 11, 12)
        state_omega = states[idx, IDX.OME].numpy()
        
        # Pick a random step along the prediction horizon
        rand_horizon_idx = random.randint(0, horizon_len - 1)
        traj_omega = trajs[idx, rand_horizon_idx, IDX.OME].numpy()
        
        print(f"Sample #{i:02d} | Dataset Index: {idx:7d}")
        print(f"  -> Current State Omega (Roll, Pitch, Yaw) : [{state_omega[0]:8.4f}, {state_omega[1]:8.4f}, {state_omega[2]:8.4f}]")
        print(f"  -> Ref Traj Omega (at Horizon Step H={rand_horizon_idx:02d}) : [{traj_omega[0]:8.4f}, {traj_omega[1]:8.4f}, {traj_omega[2]:8.4f}]")
        print("-" * 55)

def run_global_zero_check(name, states, trajs):
    """Checks the entire dataset to see if any omega axis is completely dead."""
    print(f"\n--- GLOBAL OMEGA ZERO-CHECK: {name.upper()} ---")
    
    state_omegas = states[:, IDX.OME]
    traj_omegas = trajs[:, :, IDX.OME].reshape(-1, 3) # Flatten batch and horizon
    
    axes = ["Roll (x)", "Pitch (y)", "Yaw (z)"]
    
    print("Current State (cur_state) Stats:")
    for i, axis in enumerate(axes):
        min_val = state_omegas[:, i].min().item()
        max_val = state_omegas[:, i].max().item()
        std_val = state_omegas[:, i].std().item()
        is_zero = (std_val < 1e-6) and (abs(min_val) < 1e-6)
        status = "⚠️ CONSTANT ZERO DETECTED!" if is_zero else "OK"
        print(f"  * {axis:<9}: Min = {min_val:9.4f} | Max = {max_val:9.4f} | Std = {std_val:9.4f} | Status: {status}")

    print("\nReference Trajectory (trajectory) Stats:")
    for i, axis in enumerate(axes):
        min_val = traj_omegas[:, i].min().item()
        max_val = traj_omegas[:, i].max().item()
        std_val = traj_omegas[:, i].std().item()
        is_zero = (std_val < 1e-6) and (abs(min_val) < 1e-6)
        status = "⚠️ CONSTANT ZERO DETECTED!" if is_zero else "OK"
        print(f"  * {axis:<9}: Min = {min_val:9.4f} | Max = {max_val:9.4f} | Std = {std_val:9.4f} | Status: {status}")

# ===============================
#  MAIN EXECUTION
# ===============================
if __name__ == "__main__":
    print("Loading raw training data...")
    train_states, train_trajs = load_raw_data(CONFIG["train_files"], CONFIG["data_folder"])
    print(f"Loaded {train_states.shape[0]} training samples.")

    print("Loading raw validation data...")
    val_states, val_trajs = load_raw_data(CONFIG["val_files"], CONFIG["data_folder"])
    print(f"Loaded {val_states.shape[0]} validation samples.")

    # 1. Print 10 Random Samples (State + Horizon)
    print_random_samples("Training", train_states, train_trajs, num_samples=10)
    print_random_samples("Validation", val_states, val_trajs, num_samples=10)

    # 2. Run Global Statistical Check
    run_global_zero_check("Training", train_states, train_trajs)
    run_global_zero_check("Validation", val_states, val_trajs)
    print("\nDiagnostics complete.")