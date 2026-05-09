from math import inf
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from dataclasses import dataclass
import csv
import time
import datetime
from torch.utils.tensorboard import SummaryWriter
import os
import json
import loss_fns as lf

# ===============================
#  CONSTANTS
# ===============================
VECTOR3_SIZE = 3


# Copied from the definition of DroneState in cpp code
class IDX:
    POS = slice(0, 3)    # Position
    ATT = slice(3, 7)    # w, x, y, z (Quaternion Attitude/Rotation)
    VEL = slice(7, 10)   # Velocity
    OME = slice(10, 13)  # Body Rates
    SIZE = 13

# ===============================
#  MATH HELPERS
# ===============================
# Computes the inverse of a quaternion, useful for finding rotation differences
def quaternion_inverse(q):
    w, x, y, z = q.unbind(dim=-1)
    return torch.stack([w, -x, -y, -z], dim=-1)

# Multiplies two quaternions to combine their rotations
def quaternion_multiply(q1, q2):
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    
    return torch.stack([w, x, y, z], dim=-1)

def compute_stats(tensor):
    """Computes Mean and Std for a tensor."""
    mean = tensor.mean(dim=0)
    std = tensor.std(dim=0)
    return mean, std

def normalize_with_stats(tensor, mean, std):
    """Applies (X - Mean) / Std, but forces 0 if feature is constantly zero."""
    epsilon = 1e-12
    
    normalized = (tensor - mean) / (std + epsilon)
    
    # Create a True/False mask for features where BOTH mean and std are near zero
    # This prevents division-by-zero explosions or amplifying pure noise
    zero_mask = (torch.abs(mean) <= 1e-6) & (torch.abs(std) <= 1e-6)
    
    # Replace the noisy values with 0.0
    normalized = torch.where(zero_mask, torch.zeros_like(normalized), normalized)
    
    return normalized

def denormalize_with_stats(tensor, mean, std):
    """Applies (X * Std) + Mean. Reverts normalization back to physical values."""
    return tensor * std + mean

# ==========================================
#  CALCULATE DELTAS (Relative Coordinates)
# ==========================================
def compute_trajectory_deltas(states, ref_trajs):
    state_expanded = states.unsqueeze(1)
    delta_trajs = ref_trajs.clone()
    
    # 1. Linear Subtraction (Pos, Vel, Omega)
    delta_trajs[..., IDX.POS] = ref_trajs[..., IDX.POS] - state_expanded[..., IDX.POS]
    delta_trajs[..., IDX.VEL] = ref_trajs[..., IDX.VEL] - state_expanded[..., IDX.VEL]
    delta_trajs[..., IDX.OME] = ref_trajs[..., IDX.OME] - state_expanded[..., IDX.OME]

    # 2. Quaternion Multiplication (Delta Rotation)
    q_curr = state_expanded[..., IDX.ATT] 
    q_target = ref_trajs[..., IDX.ATT]    
    q_curr_inv = quaternion_inverse(q_curr)
    q_delta = quaternion_multiply(q_curr_inv, q_target)
    delta_trajs[..., IDX.ATT] = q_delta

    return delta_trajs

# ==========================================
#  CONVERT QUATERNIONS TO 6D REPRESENTATION
# ==========================================
def quat_to_6d(q):
    """
    Converts a quaternion (w, x, y, z) to 6D rotation representation.
    """
    w, x, y, z = q.unbind(dim=-1)
    
    # First column of rotation matrix (x-axis)
    r00 = 1.0 - 2.0 * (y**2 + z**2)
    r10 = 2.0 * (x*y + w*z)
    r20 = 2.0 * (x*z - w*y)
    
    # Second column of rotation matrix (y-axis)
    r01 = 2.0 * (x*y - w*z)
    r11 = 1.0 - 2.0 * (x**2 + z**2)
    r21 = 2.0 * (y*z + w*x)
    
    return torch.stack([r00, r10, r20, r01, r11, r21], dim=-1)

def convert_state_to_6d(tensor):
    """
    Replaces the quaternion attitude (indices 3:7) in the state/traj tensor 
    with the 6D rotation representation.
    """
    pos = tensor[..., IDX.POS]
    quat = tensor[..., IDX.ATT]
    vel = tensor[..., IDX.VEL]
    ome = tensor[..., IDX.OME]
    
    rot6d = quat_to_6d(quat)
    
    # Reassemble: pos (3) + rot6d (6) + vel (3) + ome (3) = 15 total features
    return torch.cat([pos, rot6d, vel, ome], dim=-1)


# ===============================
#  DATASET CLASS
# ===============================
class UAVDataset(Dataset):
    def __init__(self, states, ref_trajs, out_rates, thrusts):
        self.n = len(states)

        # Remove current position (indices 0:3 in 6D) as it is redundant.
        # The reference trajectory has already been converted to relative deltas.
        current_state_features = states[:, 3:]

        # Flatten the trajectories into a 1D vector
        ref_trajs_flat = ref_trajs.reshape(self.n, -1)

        # Concatenate:
        self.inputs = torch.cat([current_state_features, ref_trajs_flat], dim=1)
        self.inputs = self.inputs.reshape(self.n, -1)
        
        # Combined outputs: Just the target body rates and the thrust
        self.outputs = torch.cat([out_rates, thrusts], dim=1)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return self.inputs[idx], self.outputs[idx]

# ===============================
#  MODEL (MULTI-HEAD)
# ===============================
class UAVNet(nn.Module):
    def __init__(self, input_dim, hidden_layers=None, head_dim_denom=2, dropout_p=0.01):
        super(UAVNet, self).__init__()
        if hidden_layers is None:
            hidden_layers = [256, 256, 128]

        # Shared Backbone:
        layers = []
        in_dim = input_dim
        for h in hidden_layers:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=dropout_p))
            in_dim = h
        self.backbone = nn.Sequential(*layers)

        # Divide the dimension size for the separated heads
        head_hidden_dim = in_dim // head_dim_denom 

        # DEEP HEAD FOR RATES: Predicts the 3 target body rates (roll, pitch, yaw)
        self.head_rates = nn.Sequential(
            nn.Linear(in_dim, head_hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(head_hidden_dim, VECTOR3_SIZE) 
        )

        # DEEP HEAD FOR THRUST: Predicts the 1 target thrust value
        self.head_thrust = nn.Sequential(
            nn.Linear(in_dim, head_hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(head_hidden_dim, 1)
        )

    def forward(self, x):
        # Pass input through the shared backbone first
        features = self.backbone(x)
        # Branch out to predict rates and thrust simultaneously
        rates = self.head_rates(features)
        thrust = self.head_thrust(features)
        return rates, thrust

# ===============================
#  TRAIN FUNCTION
# ===============================
def train_model(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    # Setup logging directory for TensorBoard and saved models
    log_dir = f"tensor_logs/simple_state/nmpc_training_{datetime.datetime.now().strftime('%Y.%m.%d_%H:%M:%S')}"
    os.makedirs(log_dir, exist_ok=True)

    def load_and_prep_multiple_datasets(filepaths):
        # Utility to load multiple DAgger dataset files and combine them
        all_states, all_trajs_abs, all_out_states, all_thrusts = [], [], [], []
        folder_path = "/home/horna/nmpc_workspace/src/fast_nmpc/packages/controller_module/data/"

        for filepath in filepaths:
            if not os.path.exists(folder_path+filepath):
                print(f"Warning: {filepath} not found! Skipping...")
                continue
                
            print(f"Loading {filepath}...")
            module = torch.jit.load(folder_path+filepath)
            
            data = {}
            for name, param in module.named_parameters(recurse=False):
                data[name] = param
            for name, buffer in module.named_buffers(recurse=False):
                data[name] = buffer
            
            all_states.append(data["cur_state"].float())
            all_trajs_abs.append(data["trajectory"].float())
            all_out_states.append(data["pred_states"].float())
            all_thrusts.append(data["combThrust"].float())

        if not all_states:
            raise FileNotFoundError("No valid dataset files were found in the provided list!")

        # Merge all loaded data across the batch dimension
        states = torch.cat(all_states, dim=0)
        trajs_abs = torch.cat(all_trajs_abs, dim=0)
        out_states = torch.cat(all_out_states, dim=0)
        thrusts = torch.cat(all_thrusts, dim=0)
        
        print(f"Total Combined Samples -> States: {states.shape[0]}")
        return states, trajs_abs, out_states, thrusts

    # 1. LOAD ALL RAW DATA
    print("\n--- Loading Data ---")
    train_states, train_trajs_abs, train_out_full, train_thrust_full = load_and_prep_multiple_datasets(cfg["train_files"])
    val_states, val_trajs_abs, val_out_full, val_thrust_full = load_and_prep_multiple_datasets(cfg["val_files"])
    
    # Calculate deltas ONLY for the input reference trajectory
    train_trajs = compute_trajectory_deltas(train_states, train_trajs_abs)
    val_trajs = compute_trajectory_deltas(val_states, val_trajs_abs)

    print("\n--- Converting Attitude to 6D Representation ---")
    train_states = convert_state_to_6d(train_states)
    train_trajs = convert_state_to_6d(train_trajs)
    
    val_states = convert_state_to_6d(val_states)
    val_trajs = convert_state_to_6d(val_trajs)

    print("\n--- Extracting Target Rates and Thrust ---")
    train_out = train_out_full[:, 1, IDX.OME]
    val_out = val_out_full[:, 1, IDX.OME]

    # Extract just the first thrust value from the horizon (index 0)
    # Using unsqueeze to ensure the shape is (N, 1) rather than a flat (N,)
    train_thrust = train_thrust_full[:, 0].unsqueeze(1) if train_thrust_full.dim() > 1 else train_thrust_full.unsqueeze(1)
    val_thrust = val_thrust_full[:, 0].unsqueeze(1) if val_thrust_full.dim() > 1 else val_thrust_full.unsqueeze(1)

    # 2. CALCULATE STATISTICS (INPUTS AND OUTPUTS)
    print("\n--- Calculating Statistics ---")
    stat_s_mean, stat_s_std = compute_stats(train_states)
    stat_t_mean, stat_t_std = compute_stats(train_trajs)
    
    stat_out_mean, stat_out_std = compute_stats(train_out)
    stat_thrust_mean, stat_thrust_std = compute_stats(train_thrust)

    stats_dict = {
        "state_mean": stat_s_mean.tolist(), "state_std": stat_s_std.tolist(),
        "traj_mean": stat_t_mean.tolist(),  "traj_std": stat_t_std.tolist(),
        "out_mean": stat_out_mean.tolist(), "out_std": stat_out_std.tolist(),
        "thr_mean": stat_thrust_mean.tolist(), "thr_std": stat_thrust_std.tolist()
    }

    # Save stats so they can be loaded by the C++ controller
    with open(os.path.join(log_dir, "config.json"), "w") as f:
        json.dump(stats_dict, f, indent=4)
        print("Statistics (Input & Output) saved to config.json")
    
    with open(os.path.join(log_dir, "train_config.txt"), "w") as f: 
        json.dump(cfg, f, indent=4)

    # 4. NORMALIZE DATA
    print("\n--- Normalizing Inputs and Outputs ---")
    
    train_states_norm = normalize_with_stats(train_states, stat_s_mean, stat_s_std)
    train_trajs_norm  = normalize_with_stats(train_trajs, stat_t_mean, stat_t_std)
    val_states_norm   = normalize_with_stats(val_states, stat_s_mean, stat_s_std)
    val_trajs_norm    = normalize_with_stats(val_trajs, stat_t_mean, stat_t_std)

    train_out_norm    = normalize_with_stats(train_out, stat_out_mean, stat_out_std)
    train_thrust_norm = normalize_with_stats(train_thrust, stat_thrust_mean, stat_thrust_std)
    val_out_norm      = normalize_with_stats(val_out, stat_out_mean, stat_out_std)
    val_thrust_norm   = normalize_with_stats(val_thrust, stat_thrust_mean, stat_thrust_std)

    # Package into PyTorch Dataset and DataLoader for easy batching
    train_dataset = UAVDataset(train_states_norm, train_trajs_norm, train_out_norm, train_thrust_norm)
    val_dataset = UAVDataset(val_states_norm, val_trajs_norm, val_out_norm, val_thrust_norm)

    train_loader = DataLoader(train_dataset, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg["batch_size"], shuffle=False)
    
    print(f"Data Prep Complete. Train Samples: {len(train_dataset)}")

    # ==========================================
    #  GENERATE KHADAS NPU CALIBRATION DATA
    # ==========================================
    print("\n--- Generating NPU Calibration Data (Synthetic Min-1 / Max+1) ---")
    
    calib_dir = os.path.join(log_dir, "calibration")
    os.makedirs(calib_dir, exist_ok=True)
    txt_path = os.path.join(calib_dir, "dataset.txt")
    
    inputs = train_dataset.inputs
    
    # 1. Find the global minimums and maximums for each feature across the dataset
    min_vals = torch.min(inputs, dim=0)[0]
    max_vals = torch.max(inputs, dim=0)[0]
    
    # 2. Subtract/Add 1 and reshape to (1, input_dim) to match expected batch size
    min_tensor = (min_vals - 1.0).unsqueeze(0).cpu().numpy().astype(np.float32)
    max_tensor = (max_vals + 1.0).unsqueeze(0).cpu().numpy().astype(np.float32)
    
    synthetic_samples = [min_tensor, max_tensor]
    
    # 3. Save the synthetic files
    with open(txt_path, "w") as f:
        for save_idx, sample_tensor in enumerate(synthetic_samples):
            npy_name = f"input_{save_idx}.npy"
            npy_path = os.path.join(calib_dir, npy_name)
            np.save(npy_path, sample_tensor)
            
            absolute_npy_path = os.path.abspath(npy_path)
            f.write(f"{absolute_npy_path}\n")
            
    print(f"Saved 2 synthetic calibration samples (Min-1, Max+1) to: {calib_dir}")
    print(f"Dataset text file saved with ABSOLUTE paths at: {os.path.abspath(txt_path)}")

    
    # 6. SETUP MODEL & LOSS
    model = UAVNet(
        input_dim=train_dataset.inputs.shape[1], 
        hidden_layers=cfg["hidden_layers"], 
        head_dim_denom=cfg['head_dims_denom'],
        dropout_p=cfg.get("dropout_rate", 0.01)
    ).to(device)
    
    # Custom Loss
    criterion = lf.CombinedLoss_SoftMAE(rate_weight=cfg["rates_w"], thrust_weight=cfg["thrust_w"], scale=cfg["rel_scale"], relative_weight=cfg["rel_weight"])
    
    # Setup extra criterion objects purely for logging tracking metrics
    criterion_unw = lf.CombinedLoss_SoftMAE(rate_weight=1.0, thrust_weight=1.0, scale=cfg["rel_scale"], relative_weight=cfg["rel_weight"])
    criterion_rates_only = lf.CombinedLoss_SoftMAE(rate_weight=1.0, thrust_weight=0.0, scale=cfg["rel_scale"], relative_weight=cfg["rel_weight"])
    criterion_thrust_only = lf.CombinedLoss_SoftMAE(rate_weight=0.0, thrust_weight=1.0, scale=cfg["rel_scale"], relative_weight=cfg["rel_weight"])
    
    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["l2_reg"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, threshold=2e-2)
    writer = SummaryWriter(log_dir)

    with open(os.path.join(log_dir, "model_structure.txt"), "w") as f:
        f.write(str(model))

    # Prepare stats for denormalization
    out_mean_gpu = stat_out_mean.to(device)
    out_std_gpu = stat_out_std.to(device)
    thr_mean_gpu = stat_thrust_mean.to(device)
    thr_std_gpu = stat_thrust_std.to(device)

    # 7. TRAINING LOOP
    best_val_loss = inf
    train_loss_history, val_loss_history = [], []

    for epoch in range(cfg["epochs"]):
        model.train()
        total_loss = 0.0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            
            # Split target: rates (3 features) and thrust (1 feature)
            target_rates_norm = y[:, :VECTOR3_SIZE]
            target_thrust_norm = y[:, VECTOR3_SIZE:]

            optimizer.zero_grad()
            
            # Forward pass
            pred_rates_norm, pred_thrust_norm = model(x)

            # --- DENORMALIZE FOR LOSS CALCULATION ---
            pred_rates_phys = denormalize_with_stats(pred_rates_norm, out_mean_gpu, out_std_gpu)
            pred_thrust_phys = denormalize_with_stats(pred_thrust_norm, thr_mean_gpu, thr_std_gpu)
            
            target_rates_phys = denormalize_with_stats(target_rates_norm, out_mean_gpu, out_std_gpu)
            target_thrust_phys = denormalize_with_stats(target_thrust_norm, thr_mean_gpu, thr_std_gpu)

            # Loss calculated on Physical values
            loss = criterion(pred_rates_phys, target_rates_phys, pred_thrust_phys, target_thrust_phys)

            # Backward pass & Optimizer step
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)
        train_loss_history.append(avg_train_loss)

        # ===============================
        # Validation
        # ===============================
        model.eval() # Set to evaluation mode (disables dropout)
        total_val_loss = 0.0
        total_val_loss_unweighted = 0.0
        total_val_loss_rates_softRel = 0.0
        total_val_loss_thrust_softRel = 0.0

        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                
                target_rates_norm = y[:, :VECTOR3_SIZE]
                target_thrust_norm = y[:, VECTOR3_SIZE:]

                pred_rates_norm, pred_thrust_norm = model(x)

                # --- DENORMALIZE FOR VALIDATION METRICS ---
                pred_rates_phys = denormalize_with_stats(pred_rates_norm, out_mean_gpu, out_std_gpu)
                pred_thrust_phys = denormalize_with_stats(pred_thrust_norm, thr_mean_gpu, thr_std_gpu)
                
                target_rates_phys = denormalize_with_stats(target_rates_norm, out_mean_gpu, out_std_gpu)
                target_thrust_phys = denormalize_with_stats(target_thrust_norm, thr_mean_gpu, thr_std_gpu)

                # Validation Loss (Physical)
                loss = criterion(pred_rates_phys, target_rates_phys, pred_thrust_phys, target_thrust_phys)
                total_val_loss += loss.item()
                
                # Logging custom isolated metrics
                loss_unw = criterion_unw(pred_rates_phys, target_rates_phys, pred_thrust_phys, target_thrust_phys)
                total_val_loss_unweighted += loss_unw.item()
                
                loss_r_cust = criterion_rates_only(pred_rates_phys, target_rates_phys, pred_thrust_phys, target_thrust_phys)
                total_val_loss_rates_softRel += loss_r_cust.item()
                
                loss_t_cust = criterion_thrust_only(pred_rates_phys, target_rates_phys, pred_thrust_phys, target_thrust_phys)
                total_val_loss_thrust_softRel += loss_t_cust.item()


        avg_val_loss = total_val_loss / len(val_loader)
        avg_val_unweighted = total_val_loss_unweighted / len(val_loader)
        avg_val_rates_custom = total_val_loss_rates_softRel / len(val_loader)
        avg_val_thrust_custom = total_val_loss_thrust_softRel / len(val_loader)

        # Step the Learning Rate scheduler based on validation loss
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr'] 
        
        val_loss_history.append(avg_val_loss)

        # Log metrics to TensorBoard
        writer.add_scalar("Loss/Train", avg_train_loss, epoch)
        writer.add_scalar("Loss/Validation", avg_val_loss, epoch)
        writer.add_scalar("Cstm_Loss/Unweighted", avg_val_unweighted, epoch)
        writer.add_scalar("Cstm_Loss/Rates_Only", avg_val_rates_custom, epoch)
        writer.add_scalar("Cstm_Loss/Thrust_Only", avg_val_thrust_custom, epoch)

        # Save the best performing model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(log_dir, "nmpc_traj_model.pth"))

            # Trace and save as JIT model so it can be loaded in C++ environment
            model.eval() 
            example_input = torch.randn(1, train_dataset.inputs.shape[1]).to(device)
            scripted_model = torch.jit.trace(model, example_input)
            scripted_model.save(os.path.join(log_dir, "nmpc_traj_model.pt"))


        print(f"[{epoch+1}/{cfg['epochs']}] Train: {avg_train_loss:.6f} | Val: {avg_val_loss:.6f} | Rates CstmLoss: {avg_val_rates_custom:.6f} | Thrust CstmLoss: {avg_val_thrust_custom:.6f}| Current LR: {current_lr}")

    writer.close()
    
    # Plot final loss curve
    plt.figure(figsize=(8,5))
    plt.plot(train_loss_history, label="Train Loss")
    plt.plot(val_loss_history, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (Physical SoftRelative)")
    plt.legend()
    plt.grid(True)
    plt.show()

    return model

if __name__ == "__main__":
    CONFIG = {
        "train_files": ["dataset_DAgger_1_2g.pt", "dataset_DAgger_1_3g.pt", "dataset_DAgger_1_4g.pt",
                        "dataset_DAgger_2_2g.pt", "dataset_DAgger_2_3g.pt", "dataset_DAgger_2_4g.pt",
                        "dataset_DAgger_3_2g.pt", "dataset_DAgger_3_3g.pt", "dataset_DAgger_3_4g.pt",
                        "dataset_DAgger_4_2g.pt", "dataset_DAgger_4_3g.pt", "dataset_DAgger_4_4g.pt",
                        "dataset_DAgger_5_2g.pt", "dataset_DAgger_5_3g.pt", "dataset_DAgger_5_4g.pt",
                        "dataset_DAgger_6_2g.pt", "dataset_DAgger_6_3g.pt", "dataset_DAgger_6_4g.pt",
                        "dataset_DAgger_7_2g.pt", "dataset_DAgger_7_3g.pt", "dataset_DAgger_7_4g.pt"],

        "val_files": ["valset_DAgger_2g.pt", "valset_DAgger_3g.pt", "valset_DAgger_4g.pt"],

        "epochs": 35,
        "batch_size": 256,
        "learning_rate": 1e-4,
        "l2_reg": 1e-5,
        "dropout_rate": 0.01,
        "hidden_layers": [400, 400, 300, 300],
        "head_dims_denom": 2,
        "rates_w": 20.0,
        "thrust_w": 1.0,
        "rel_scale": 0.01, # DOES NOT MAKE SENSE TO USE UNLESS I 'UN-DELTA' THE OUTPUT!
        "rel_weight": 0.0  # --||-- -- 0.0 means NOT USED - !Pure MAE!
    }
    model = train_model(CONFIG)