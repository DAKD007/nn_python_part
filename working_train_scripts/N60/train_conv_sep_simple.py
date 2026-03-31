from math import inf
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

# =============================================================================
#  CONSTANTS
# =============================================================================
DRONESTATE_SIZE = 13
VECTOR3_SIZE = 3
VECTOR4_SIZE = 4
FIXED_TRAJ_LEN = 61 # prediction horizon + 1 [21/61]

L_TRAJ = 61 
L_PRED = 61 
L_CTRL = 60 
STATE_DIM_6D = 15 # 3(pos) + 6(rot) + 3(vel) + 3(omega)

# Slicing indices for the raw 13D drone state vector
class IDX:
    POS = slice(0, 3)    # x, y, z
    ATT = slice(3, 7)    # w, x, y, z (Quaternion)
    VEL = slice(7, 10)   # vx, vy, vz
    OME = slice(10, 13)  # ox, oy, oz
    SIZE = 13

# =============================================================================
#  MATH HELPERS
# =============================================================================
def quaternion_inverse(q):
    w, x, y, z = q.unbind(dim=-1)
    return torch.stack([w, -x, -y, -z], dim=-1)

def quaternion_multiply(q1, q2):
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    
    return torch.stack([w, x, y, z], dim=-1)

def compute_stats(tensor):
    mean = tensor.mean(dim=0)
    std = tensor.std(dim=0)
    return mean, std

def normalize_with_stats(tensor, mean, std):
    # Z-score normalization. Forces 0.0 if the feature is static (std near 0)
    epsilon = 1e-12
    normalized = (tensor - mean) / (std + epsilon)
    zero_mask = (torch.abs(mean) <= 1e-6) & (torch.abs(std) <= 1e-6)
    normalized = torch.where(zero_mask, torch.zeros_like(normalized), normalized)
    return normalized

def denormalize_with_stats(tensor, mean, std):
    return tensor * std + mean

# =============================================================================
#  PHYSICS & COORDINATE TRANSFORMATIONS
# =============================================================================
def compute_trajectory_deltas(states, ref_trajs):
    # Converts absolute trajectory into targets relative to the drone's current state
    state_expanded = states.unsqueeze(1)
    delta_trajs = ref_trajs.clone()
    
    delta_trajs[..., IDX.POS] = ref_trajs[..., IDX.POS] - state_expanded[..., IDX.POS]
    delta_trajs[..., IDX.VEL] = ref_trajs[..., IDX.VEL] - state_expanded[..., IDX.VEL]
    delta_trajs[..., IDX.OME] = ref_trajs[..., IDX.OME] - state_expanded[..., IDX.OME]

    q_curr = state_expanded[..., IDX.ATT] 
    q_target = ref_trajs[..., IDX.ATT]    
    q_curr_inv = quaternion_inverse(q_curr)
    q_delta = quaternion_multiply(q_curr_inv, q_target)
    delta_trajs[..., IDX.ATT] = q_delta

    return delta_trajs

def quat_to_6d(q):
    # Converts 4D quaternion to continuous 6D rotation representation for better NN learning
    w, x, y, z = q.unbind(dim=-1)
    
    r00 = 1.0 - 2.0 * (y**2 + z**2)
    r10 = 2.0 * (x*y + w*z)
    r20 = 2.0 * (x*z - w*y)
    
    r01 = 2.0 * (x*y - w*z)
    r11 = 1.0 - 2.0 * (x**2 + z**2)
    r21 = 2.0 * (y*z + w*x)
    
    return torch.stack([r00, r10, r20, r01, r11, r21], dim=-1)

def convert_state_to_6d(tensor):
    # Swaps quaternion for 6D representation. Total features: 3 + 6 + 3 + 3 = 15
    pos = tensor[..., IDX.POS]
    quat = tensor[..., IDX.ATT]
    vel = tensor[..., IDX.VEL]
    ome = tensor[..., IDX.OME]
    
    rot6d = quat_to_6d(quat)
    return torch.cat([pos, rot6d, vel, ome], dim=-1) 

# =============================================================================
#  DATASET CLASS
# =============================================================================
class UAVDataset(Dataset):
    def __init__(self, states, ref_trajs, out_rates, thrusts):
        self.n = len(states)

        # Drop global position (redundant). Shape: (N, 12)
        self.states = states[:, 3:]

        # Transpose trajectory for Conv1d. (Batch, Length, Channels) -> (N, 15, 61)
        self.trajs = ref_trajs.transpose(1, 2)
        
        # Targets: rates (3) + thrust (1). Shape: (N, 4)
        self.outputs = torch.cat([out_rates, thrusts], dim=1)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return (self.states[idx], self.trajs[idx]), self.outputs[idx]

# =============================================================================
#  MODEL (Two-Tower Conv1D + Multi-Head MLP)
# =============================================================================
class UAVNet(nn.Module):
    def __init__(self, state_dim=12, traj_channels=15, traj_length=61, backbone_layers=None, rates_head_layers=None, thrust_head_layers=None, dropout_p=0.01):
        super(UAVNet, self).__init__()
        
        # ---------------------------------------------------------
        # 1. INDEPENDENT CONVOLUTIONAL EXTRACTORS (The Fix)
        # ---------------------------------------------------------
        # Extractor exclusively for Body Rates
        self.rates_extractor = nn.Sequential(
            nn.Conv1d(in_channels=traj_channels, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2), 
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2), 
            nn.Conv1d(in_channels=32, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Flatten() 
        )

        # Extractor exclusively for Thrust
        self.thrust_extractor = nn.Sequential(
            nn.Conv1d(in_channels=traj_channels, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2), 
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2), 
            nn.Conv1d(in_channels=32, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Flatten() 
        )
        
        # ---------------------------------------------------------
        # 2. AUTO-CALCULATE DIMENSIONS
        # ---------------------------------------------------------
        dummy_traj = torch.zeros(1, traj_channels, traj_length)
        with torch.no_grad():
            extracted_traj_dim = self.rates_extractor(dummy_traj).shape[1]
            
        combined_dim = state_dim + extracted_traj_dim
        
        # ---------------------------------------------------------
        # 3. COMPLETELY UNCOUPLED HEADS
        # ---------------------------------------------------------
        # We completely remove the shared backbone. Each head gets its own full MLP.
        
        if rates_head_layers is None:
            rates_head_layers = [256, 128]
            
        r_layers = []
        r_in = combined_dim
        for h in rates_head_layers:
            r_layers.append(nn.Linear(r_in, h))
            r_layers.append(nn.ReLU())
            r_layers.append(nn.Dropout(p=dropout_p))
            r_in = h
        r_layers.append(nn.Linear(r_in, VECTOR3_SIZE))
        self.head_rates = nn.Sequential(*r_layers)

        if thrust_head_layers is None:
            thrust_head_layers = [256, 128]
            
        t_layers = []
        t_in = combined_dim
        for h in thrust_head_layers:
            t_layers.append(nn.Linear(t_in, h))
            t_layers.append(nn.ReLU())
            t_layers.append(nn.Dropout(p=dropout_p))
            t_in = h
        t_layers.append(nn.Linear(t_in, 1))
        self.head_thrust = nn.Sequential(*t_layers)

    def forward(self, state, traj):
        # 1. Extract trajectory features independently
        rates_traj_features = self.rates_extractor(traj)
        thrust_traj_features = self.thrust_extractor(traj)
        
        # 2. Concatenate state independently
        x_rates = torch.cat([state, rates_traj_features], dim=1)
        x_thrust = torch.cat([state, thrust_traj_features], dim=1)
        
        # 3. Predict independently
        rates = self.head_rates(x_rates)
        thrust = self.head_thrust(x_thrust)
        
        return rates, thrust

# =============================================================================
#  TRAINING PIPELINE
# =============================================================================
def train_model(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    log_dir = f"tensor_logs/simple_state_N60_conv/nmpc_training_{datetime.datetime.now().strftime('%Y.%m.%d_%H:%M:%S')}"
    os.makedirs(log_dir, exist_ok=True)

    def load_and_prep_multiple_datasets(filepaths):
        all_states, all_trajs_abs, all_out_states, all_thrusts = [], [], [], []
        folder_path = "/home/horna/nmpc_workspace/src/fast_nmpc/packages/controller_module/data/"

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
            all_out_states.append(data["pred_states"].float())
            all_thrusts.append(data["combThrust"].float())

        if not all_states:
            raise FileNotFoundError("No valid dataset files were found in the provided list!")

        states = torch.cat(all_states, dim=0)
        trajs_abs = torch.cat(all_trajs_abs, dim=0)
        out_states = torch.cat(all_out_states, dim=0)
        thrusts = torch.cat(all_thrusts, dim=0)
        
        return states, trajs_abs, out_states, thrusts

    print("\n--- Loading Data ---")
    train_states, train_trajs_abs, train_out_full, train_thrust_full = load_and_prep_multiple_datasets(cfg["train_files"])
    val_states, val_trajs_abs, val_out_full, val_thrust_full = load_and_prep_multiple_datasets(cfg["val_files"])
    
    # Compute relative targets
    train_trajs = compute_trajectory_deltas(train_states, train_trajs_abs)
    val_trajs = compute_trajectory_deltas(val_states, val_trajs_abs)

    print("\n--- Converting Attitude to 6D Representation ---")
    train_states = convert_state_to_6d(train_states)
    train_trajs = convert_state_to_6d(train_trajs)
    val_states = convert_state_to_6d(val_states)
    val_trajs = convert_state_to_6d(val_trajs)

    print("\n--- Extracting Targets ---")
    train_out = train_out_full[:, 1, IDX.OME]
    val_out = val_out_full[:, 1, IDX.OME]

    train_thrust = train_thrust_full[:, 0].unsqueeze(1) if train_thrust_full.dim() > 1 else train_thrust_full.unsqueeze(1)
    val_thrust = val_thrust_full[:, 0].unsqueeze(1) if val_thrust_full.dim() > 1 else val_thrust_full.unsqueeze(1)

    # Statistics & Normalization
    print("\n--- Calculating Statistics & Normalizing ---")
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

    with open(os.path.join(log_dir, "config.json"), "w") as f:
        json.dump(stats_dict, f, indent=4)
    with open(os.path.join(log_dir, "train_config.txt"), "w") as f: 
        json.dump(cfg, f, indent=4)

    train_states_norm = normalize_with_stats(train_states, stat_s_mean, stat_s_std)
    train_trajs_norm  = normalize_with_stats(train_trajs, stat_t_mean, stat_t_std)
    val_states_norm   = normalize_with_stats(val_states, stat_s_mean, stat_s_std)
    val_trajs_norm    = normalize_with_stats(val_trajs, stat_t_mean, stat_t_std)

    train_out_norm    = normalize_with_stats(train_out, stat_out_mean, stat_out_std)
    train_thrust_norm = normalize_with_stats(train_thrust, stat_thrust_mean, stat_thrust_std)
    val_out_norm      = normalize_with_stats(val_out, stat_out_mean, stat_out_std)
    val_thrust_norm   = normalize_with_stats(val_thrust, stat_thrust_mean, stat_thrust_std)

    train_dataset = UAVDataset(train_states_norm, train_trajs_norm, train_out_norm, train_thrust_norm)
    val_dataset = UAVDataset(val_states_norm, val_trajs_norm, val_out_norm, val_thrust_norm)

    train_loader = DataLoader(train_dataset, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg["batch_size"], shuffle=False)
    
    # Model Setup
    model = UAVNet(
        state_dim=12,
        traj_channels=15,
        traj_length=FIXED_TRAJ_LEN, 
        backbone_layers=cfg["backbone_layers"], 
        rates_head_layers=cfg["rates_head_layers"],
        thrust_head_layers=cfg["thrust_head_layers"],
        dropout_p=cfg.get("dropout_rate", 0.01)
    ).to(device)
    
    # Main loss operates on normalized data
    criterion = lf.CombinedLoss_SoftMAE(rate_weight=cfg["rates_w"], thrust_weight=cfg["thrust_w"], scale=cfg["rel_scale"], relative_weight=cfg["rel_weight"])
    
    # Custom physical losses
    criterion_unw = lf.CombinedLoss_SoftMAE(rate_weight=1.0, thrust_weight=1.0, scale=cfg["rel_scale"], relative_weight=cfg["rel_weight"])
    criterion_rates_only = lf.CombinedLoss_SoftMAE(rate_weight=1.0, thrust_weight=0.0, scale=cfg["rel_scale"], relative_weight=cfg["rel_weight"])
    criterion_thrust_only = lf.CombinedLoss_SoftMAE(rate_weight=0.0, thrust_weight=1.0, scale=cfg["rel_scale"], relative_weight=cfg["rel_weight"])
    
    # Optimizer changed to AdamW
    optimizer = optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["l2_reg"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, threshold=2e-2)
    writer = SummaryWriter(log_dir)

    with open(os.path.join(log_dir, "model_structure.txt"), "w") as f:
        f.write(str(model))

    # Move stats to GPU for denormalization
    out_mean_gpu = stat_out_mean.to(device)
    out_std_gpu = stat_out_std.to(device)
    thr_mean_gpu = stat_thrust_mean.to(device)
    thr_std_gpu = stat_thrust_std.to(device)

    best_val_loss = inf
    train_loss_history, val_loss_history = [], []

    print(f"Data Prep Complete. Train Samples: {len(train_dataset)}")

    # Training Loop
    for epoch in range(cfg["epochs"]):
        model.train()
        total_loss = 0.0

        for (state, traj), y in train_loader:
            state, traj, y = state.to(device), traj.to(device), y.to(device)
            
            target_rates_norm = y[:, :VECTOR3_SIZE]
            target_thrust_norm = y[:, VECTOR3_SIZE:]

            optimizer.zero_grad()
            pred_rates_norm, pred_thrust_norm = model(state, traj)

            # MAIN LOSS CALCULATED ON NORMALIZED DATA
            loss = criterion(pred_rates_norm, target_rates_norm, pred_thrust_norm, target_thrust_norm)
            
            loss.backward()
            
            # APPLY GRADIENT CLIPPING
            if cfg.get("grad_clip", 0.0) > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg["grad_clip"])
                
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)
        train_loss_history.append(avg_train_loss)

        # Validation Loop
        model.eval()
        total_val_loss = 0.0
        total_val_loss_unweighted = 0.0
        total_val_loss_rates_softRel = 0.0
        total_val_loss_thrust_softRel = 0.0

        with torch.no_grad():
            for (state, traj), y in val_loader:
                state, traj, y = state.to(device), traj.to(device), y.to(device)
                
                target_rates_norm = y[:, :VECTOR3_SIZE]
                target_thrust_norm = y[:, VECTOR3_SIZE:]

                pred_rates_norm, pred_thrust_norm = model(state, traj)

                # Validation Loss (Normalized space)
                loss = criterion(pred_rates_norm, target_rates_norm, pred_thrust_norm, target_thrust_norm)
                total_val_loss += loss.item()

                # Denormalize ONLY for custom logging metrics
                pred_rates_phys = denormalize_with_stats(pred_rates_norm, out_mean_gpu, out_std_gpu)
                pred_thrust_phys = denormalize_with_stats(pred_thrust_norm, thr_mean_gpu, thr_std_gpu)
                target_rates_phys = denormalize_with_stats(target_rates_norm, out_mean_gpu, out_std_gpu)
                target_thrust_phys = denormalize_with_stats(target_thrust_norm, thr_mean_gpu, thr_std_gpu)
                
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

        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr'] 
        val_loss_history.append(avg_val_loss)

        # Logging names remain unchanged
        writer.add_scalar("Loss/Train", avg_train_loss, epoch)
        writer.add_scalar("Loss/Validation", avg_val_loss, epoch)
        writer.add_scalar("Cstm_Loss/Unweighted", avg_val_unweighted, epoch)
        writer.add_scalar("Cstm_Loss/Rates_Only", avg_val_rates_custom, epoch)
        writer.add_scalar("Cstm_Loss/Thrust_Only", avg_val_thrust_custom, epoch)

        # Checkpointing & PyTorch JIT Tracing
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(log_dir, "nmpc_traj_model.pth"))

            model.eval() 
            example_state = torch.randn(1, 12).to(device)
            example_traj = torch.randn(1, 15, FIXED_TRAJ_LEN).to(device)
            scripted_model = torch.jit.trace(model, (example_state, example_traj))
            scripted_model.save(os.path.join(log_dir, "nmpc_traj_model.pt"))

        print(f"[{epoch+1}/{cfg['epochs']}] Train(Norm): {avg_train_loss:.4f} | Val(Norm): {avg_val_loss:.4f} | Rates Phys: {avg_val_rates_custom:.4f} | Thrust Phys: {avg_val_thrust_custom:.4f} | LR: {current_lr}")

    writer.close()
    
    plt.figure(figsize=(8,5))
    plt.plot(train_loss_history, label="Train Loss (Normalized)")
    plt.plot(val_loss_history, label="Val Loss (Normalized)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.show()

    return model

if __name__ == "__main__":
    CONFIG = {
        "train_files": ["dataset_DAgger_N60_1_2g.pt", "dataset_DAgger_N60_1_3g.pt", "dataset_DAgger_N60_1_4g.pt",
                        "dataset_DAgger_N60_2_2g.pt", "dataset_DAgger_N60_2_3g.pt", "dataset_DAgger_N60_2_4g.pt",
                        "dataset_DAgger_N60_3_2g.pt", "dataset_DAgger_N60_3_3g.pt", "dataset_DAgger_N60_3_4g.pt",
                        "dataset_DAgger_N60_4_2g.pt", "dataset_DAgger_N60_4_3g.pt", "dataset_DAgger_N60_4_4g.pt",
                        "dataset_DAgger_N60_5_2g.pt", "dataset_DAgger_N60_5_3g.pt", "dataset_DAgger_N60_5_4g.pt",
                        "dataset_DAgger_N60_6_2g.pt", "dataset_DAgger_N60_6_3g.pt", "dataset_DAgger_N60_6_4g.pt",
                        "dataset_DAgger_N60_7_2g.pt", "dataset_DAgger_N60_7_3g.pt", "dataset_DAgger_N60_7_4g.pt"],
        "val_files": ["valset_DAgger_N60_2g.pt", "valset_DAgger_N60_3g.pt", "valset_DAgger_N60_4g.pt"],
        "epochs": 35,
        "batch_size": 256,
        "learning_rate": 2e-4,
        "l2_reg": 1e-4,
        "dropout_rate": 0.05,
        
        # New Early Branching Architecture
        "backbone_layers": None,           # Post-Conv shared logic - none, the NN are completely separated
        "rates_head_layers": [300, 200, 100],    # Private layers for Rates
        "thrust_head_layers": [300, 200, 100],   # Private layers for Thrust
        
        # Optimizer protections
        "grad_clip": 1.0,
        
        "rates_w": 1.0,
        "thrust_w": 1.0,
        "rel_scale": 0.01,
        "rel_weight": 0.0
    }
    model = train_model(CONFIG)