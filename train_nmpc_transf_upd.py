from math import inf
import math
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

# ===============================
#  CONSTANTS
# ===============================
DRONESTATE_SIZE = 13
VECTOR3_SIZE = 3
VECTOR4_SIZE = 4
FIXED_TRAJ_LEN = 21

CURRENT_STATE_DIM = 10 
TRAJ_POINT_DIM = 13

class IDX:
    POS = slice(0, 3)    # x, y, z
    ATT = slice(3, 7)    # w, x, y, z (Quaternion)
    VEL = slice(7, 10)   # vx, vy, vz
    OME = slice(10, 13)  # ox, oy, oz
    SIZE = 13

# ===============================
#  FILES CONFIGURATION
# ===============================
FOLDER_PATH = "/home/horna/nmpc_workspace/src/fast_nmpc/packages/controller_module/data"

TRAIN_FILES = [
    "dataset_1_1.5g.csv", "dataset_1_2.5g.csv", "dataset_1_3.5g.csv", "dataset_1_4.5g.csv",
    "dataset_3_1.5g.csv", "dataset_3_2.5g.csv", "dataset_3_3.5g.csv", "dataset_3_4.5g.csv"
]

VAL_FILES = [
    "dataset_2_1.5g.csv", "dataset_2_2.5g.csv", "dataset_2_3.5g.csv", "dataset_2_4.5g.csv"
]

# ===============================
#  MATH HELPERS
# ===============================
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

def parse_drone_state(values):
    return torch.tensor([float(v) for v in values], dtype=torch.float32)

def compute_stats(tensor):
    """Computes Mean and Std for a tensor."""
    mean = tensor.mean(dim=0)
    std = tensor.std(dim=0)
    return mean, std

def normalize_with_stats(tensor, mean, std):
    """Applies (X - Mean) / Std."""
    epsilon = 1e-8
    return (tensor - mean) / (std + epsilon)

# ===============================
#  CSV LOADER (RAW + DELTA)
# ===============================
def load_csv_raw(filename):
    """
    Loads CSV, calculates Deltas (Relative States), 
    but DOES NOT NORMALIZE yet.
    """
    timestamps = []
    states = []
    ref_trajs = []
    out_rates = []
    thrusts = []
    
    full_path = os.path.join(FOLDER_PATH, filename)
    print(f"Loading: {filename} ...")

    with open(full_path, newline='') as csvfile:
        reader = csv.reader(csvfile)
        next(reader)  # skip header

        for row in reader:
            row = [v for v in row if v]

            timestamp = float(row[0])
            refType = bool(int(row[1]))
            lenOfTraj = int(row[2])

            if not refType:
                continue

            idx = 3
            state = parse_drone_state(row[idx: idx + DRONESTATE_SIZE])
            idx += DRONESTATE_SIZE

            curr_traj = []
            for _ in range(lenOfTraj):
                ds = parse_drone_state(row[idx: idx + DRONESTATE_SIZE])
                curr_traj.append(ds)
                idx += DRONESTATE_SIZE

            traj = torch.stack(curr_traj)
            if lenOfTraj > FIXED_TRAJ_LEN:
                traj = traj[:FIXED_TRAJ_LEN]
            elif lenOfTraj < FIXED_TRAJ_LEN:
                last = traj[-1].unsqueeze(0)
                repeat_n = FIXED_TRAJ_LEN - lenOfTraj
                traj = torch.cat([traj, last.repeat(repeat_n, 1)], dim=0)

            out_rate = parse_drone_state(row[idx: idx + VECTOR3_SIZE])
            idx += VECTOR3_SIZE
            thrust = parse_drone_state(row[idx: idx + VECTOR4_SIZE])

            timestamps.append(timestamp)
            states.append(state)
            ref_trajs.append(traj)
            out_rates.append(out_rate)
            thrusts.append(thrust)

    # Convert to Tensors
    states = torch.stack(states)
    ref_trajs = torch.stack(ref_trajs)
    out_rates = torch.stack(out_rates)
    thrusts = torch.stack(thrusts)

    #  CALCULATE DELTAS (Relative Coordinates)  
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

    # Return raw tensors (un-normalized)
    return states, delta_trajs, out_rates, thrusts

def load_dataset_group(file_list):
    """Loads a list of CSVs and concatenates them into single tensors."""
    all_states, all_trajs, all_outs, all_thrusts = [], [], [], []
    
    t0 = time.time()
    for f in file_list:
        s, t, o, th = load_csv_raw(f)
        all_states.append(s)
        all_trajs.append(t)
        all_outs.append(o)
        all_thrusts.append(th)
        print(f"File {f} loaded.")
    
    print(f"Group loaded in {time.time() - t0:.2f}s")
    
    return (
        torch.cat(all_states), 
        torch.cat(all_trajs), 
        torch.cat(all_outs), 
        torch.cat(all_thrusts)
    )

# ===============================
#  DATASET CLASS
# ===============================
class UAVDataset(Dataset):
    def __init__(self, states, ref_trajs, out_states, thrusts):
        self.n = len(states)

        # 1. State (Context)
        # Remove position (first 3) -> size 10
        self.current_states = states[:, 3:] 
        
        # 2. Trajectory Sequence
        # Keep shape (N, 21, 13)
        self.trajectories = ref_trajs 
        
        # 3. Outputs
        self.outputs = torch.cat([out_states, thrusts], dim=1)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        # Return tuple: (Current State, Trajectory Sequence), Output
        return (self.current_states[idx], self.trajectories[idx]), self.outputs[idx]

# ===============================
#  POSITIONAL ENCODING
# ===============================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=50):
        super().__init__()
        # Create constant PE matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer (not a learnable parameter)
        self.register_buffer('pe', pe.unsqueeze(0)) # Shape (1, max_len, d_model)

    def forward(self, x):
        # x shape: (Batch, Seq_Len, D_Model)
        # Add PE to the input embeddings
        return x + self.pe[:, :x.size(1)]

# ===============================
#  TRANSFORMER MODEL
# ===============================
class UAVTransformer(nn.Module):
    def __init__(self, d_model=64, nhead=4, num_layers=3, dim_feedforward=128, dropout=0.1):
        super(UAVTransformer, self).__init__()
        
        # 1. Input Projections (Map different input sizes to d_model)
        self.state_embed = nn.Linear(CURRENT_STATE_DIM, d_model) # 10 -> 64
        self.traj_embed = nn.Linear(TRAJ_POINT_DIM, d_model)     # 13 -> 64
        
        # 2. Positional Encoding
        self.pos_encoder = PositionalEncoding(d_model, max_len=FIXED_TRAJ_LEN + 5)
        
        # 3. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)
        
        # 4. Output Head
        # We process the "State" token (Index 0) to predict control
        self.decoder_head = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Linear(dim_feedforward, 7) # 3 Rates + 4 Thrusts
        )

    def forward(self, state, traj):
        # state: (Batch, 10)
        # traj:  (Batch, 21, 13)

        # 1. Create Embeddings
        state_token = self.state_embed(state).unsqueeze(1) # (Batch, 1, d_model)
        traj_tokens = self.traj_embed(traj)                # (Batch, 21, d_model)
        
        # 2. Concatenate [State, Trajectory...]
        # Sequence Length becomes 22
        x = torch.cat([state_token, traj_tokens], dim=1)
        
        # 3. Add Positional Encoding
        x = self.pos_encoder(x)
        
        # 4. Transformer Pass
        x = self.transformer_encoder(x)
        
        # 5. Prediction
        # Take the 0-th token (the modified "State" token) as it contains context of the whole sequence
        cls_token = x[:, 0, :] 
        output = self.decoder_head(cls_token)
        
        return output

# ===============================
#  TRAIN FUNCTION
# ===============================
def train_model(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    log_dir = f"tensor_logs/transformer/normDelta/nmpc_training_{datetime.datetime.now().strftime('%Y.%m.%d_%H:%M:%S')}"
    os.makedirs(log_dir, exist_ok=True)

    # 1. LOAD ALL RAW DATA
    print("\n--- Loading Training Data ---")
    train_states, train_trajs, train_out, train_thrust = load_dataset_group(TRAIN_FILES)
    
    print("\n--- Loading Validation Data ---")
    val_states, val_trajs, val_out, val_thrust = load_dataset_group(VAL_FILES)

    # 2. CALCULATE GLOBAL STATS (From Training Data ONLY)
    print("\n--- Calculating Global Statistics ---")
    stat_s_mean, stat_s_std = compute_stats(train_states)
    stat_t_mean, stat_t_std = compute_stats(train_trajs) # This is now statistics of the DELTAS
    stat_out_mean, stat_out_std = compute_stats(train_out)
    stat_thr_mean, stat_thr_std = compute_stats(train_thrust)

    # Move output stats to device for Denormalization in logging
    gpu_out_mean = stat_out_mean.to(device)
    gpu_out_std = stat_out_std.to(device)
    gpu_thr_mean = stat_thr_mean.to(device)
    gpu_thr_std = stat_thr_std.to(device)

    # 3. SAVE STATS TO JSON
    stats_dict = {
        "state_mean": stat_s_mean.tolist(), "state_std": stat_s_std.tolist(),
        "traj_mean": stat_t_mean.tolist(),  "traj_std": stat_t_std.tolist(),
        "out_mean": stat_out_mean.tolist(), "out_std": stat_out_std.tolist(),
        "thr_mean": stat_thr_mean.tolist(), "thr_std": stat_thr_std.tolist()
    }
    with open(os.path.join(log_dir, "config.json"), "w") as f:
        json.dump(stats_dict, f, indent=4)
        print("Statistics saved to config.json")
    
    # Save training config as well
    with open(os.path.join(log_dir, "train_config.txt"), "w") as f:
        json.dump(cfg, f, indent=4)

    # 4. NORMALIZE DATA (Train AND Val using Train Stats)
    print("\n--- Normalizing Data ---")
    
    # Train
    train_states_norm = normalize_with_stats(train_states, stat_s_mean, stat_s_std)
    train_trajs_norm  = normalize_with_stats(train_trajs, stat_t_mean, stat_t_std)
    train_out_norm    = normalize_with_stats(train_out, stat_out_mean, stat_out_std)
    train_thrust_norm = normalize_with_stats(train_thrust, stat_thr_mean, stat_thr_std)

    # Validation (MUST use training stats)
    val_states_norm   = normalize_with_stats(val_states, stat_s_mean, stat_s_std)
    val_trajs_norm    = normalize_with_stats(val_trajs, stat_t_mean, stat_t_std)
    val_out_norm      = normalize_with_stats(val_out, stat_out_mean, stat_out_std)
    val_thrust_norm   = normalize_with_stats(val_thrust, stat_thr_mean, stat_thr_std)

    # 5. CREATE DATASETS
    train_dataset = UAVDataset(train_states_norm, train_trajs_norm, train_out_norm, train_thrust_norm)
    val_dataset = UAVDataset(val_states_norm, val_trajs_norm, val_out_norm, val_thrust_norm)

    train_loader = DataLoader(train_dataset, batch_size=cfg["batch_size"], shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg["batch_size"], shuffle=False, drop_last=False)
    
    print(f"Data Prep Complete. Train Samples: {len(train_dataset)} | Val Samples: {len(val_dataset)}")

    # 6. SETUP MODEL
    model = UAVTransformer(
        d_model=cfg["d_model"],
        nhead=cfg["nhead"],
        num_layers=cfg["num_layers"],
        dim_feedforward=cfg["dim_feedforward"],
        dropout=cfg["dropout"]
    ).to(device)
    print(f"Model Parameters: {sum(p.numel() for p in model.parameters())}")
    
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])

    #Lets try scheduler:
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)


    writer = SummaryWriter(log_dir)

    # 7. TRAINING LOOP
    best_val_loss = inf
    w_out_state = cfg["rates_w"]
    w_thrust = cfg["thrust_w"]
    
    train_loss_history, val_loss_history = [], []

    for epoch in range(cfg["epochs"]):
        model.train()
        total_loss, total_out_state_loss, total_thrust_loss = 0.0, 0.0, 0.0

        for (x_state, x_traj), y in train_loader:
            x_state, x_traj = x_state.to(device), x_traj.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            y_pred = model(x_state, x_traj)

            # Split outputs
            pred_out_state = y_pred[:, :VECTOR3_SIZE]
            pred_thrust = y_pred[:, VECTOR3_SIZE:]
            target_out_state = y[:, :VECTOR3_SIZE]
            target_thrust = y[:, VECTOR3_SIZE:]

            loss_out_state = criterion(pred_out_state, target_out_state)
            loss_thrust = criterion(pred_thrust, target_thrust)
            loss = w_out_state * loss_out_state + w_thrust * loss_thrust

            loss.backward()
            
            # Gradient Clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()

            total_loss += loss.item()
            total_out_state_loss += loss_out_state.item()
            total_thrust_loss += loss_thrust.item()

        avg_train_loss = total_loss / len(train_loader)
        avg_out_state_loss = total_out_state_loss / len(train_loader)
        avg_thrust_loss = total_thrust_loss / len(train_loader)
        train_loss_history.append(avg_train_loss)

        # Validation
        model.eval()
        total_val_loss, total_val_out_state_loss, total_val_thrust_loss = 0.0, 0.0, 0.0
        total_phys_rates_loss, total_phys_thrust_loss = 0.0, 0.0
        with torch.no_grad():
            for (x_state, x_traj), y in val_loader:
                x_state, x_traj = x_state.to(device), x_traj.to(device)
                y = y.to(device)
                
                y_pred = model(x_state, x_traj)

                pred_out_state = y_pred[:, :VECTOR3_SIZE]
                pred_thrust = y_pred[:, VECTOR3_SIZE:]
                target_out_state = y[:, :VECTOR3_SIZE]
                target_thrust = y[:, VECTOR3_SIZE:]

                # Normalized Loss
                loss_val = w_out_state * criterion(pred_out_state, target_out_state) + \
                           w_thrust * criterion(pred_thrust, target_thrust)
                total_val_loss += loss_val.item()

                # Physical (Denormalized) Loss for logging
                phys_pred_rates = (pred_out_state * gpu_out_std) + gpu_out_mean
                phys_targ_rates = (target_out_state * gpu_out_std) + gpu_out_mean
                phys_pred_thrust = (pred_thrust * gpu_thr_std) + gpu_thr_mean
                phys_targ_thrust = (target_thrust * gpu_thr_std) + gpu_thr_mean

                total_phys_rates_loss += criterion(phys_pred_rates, phys_targ_rates).item()
                total_phys_thrust_loss += criterion(phys_pred_thrust, phys_targ_thrust).item()

        #Keeping the overall val loss non afected to see values PyTorch works with
        avg_val_loss = total_val_loss / len(val_loader)
        val_loss_history.append(avg_val_loss)

        #Use scheduler for learning step
        scheduler.step(avg_val_loss)

        #Log the Rates and Thrust with error to the real output (denormalize)
        avg_phys_rates_loss = total_phys_rates_loss / len(val_loader)
        avg_phys_thrust_loss = total_phys_thrust_loss / len(val_loader)

        # TensorBoard
        writer.add_scalar("Loss/Train", avg_train_loss, epoch)
        writer.add_scalar("Loss/Train_OutState", avg_out_state_loss, epoch)
        writer.add_scalar("Loss/Train_Thrust", avg_thrust_loss, epoch)
        writer.add_scalar("Loss/Validation", avg_val_loss, epoch)
        writer.add_scalar("Loss/Val_OutState", avg_phys_rates_loss, epoch)
        writer.add_scalar("Loss/Val_Thrust", avg_phys_thrust_loss, epoch)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(log_dir, "nmpc_traj_model.pth"))

        current_lr = optimizer.param_groups[0]['lr']
        print(f"[{epoch+1}/{cfg['epochs']}] Train: {avg_train_loss:.5f} | Val: {avg_val_loss:.5f} | LR: {current_lr:.1e}")

    writer.close()
    
    # Plot
    plt.figure(figsize=(8,5))
    plt.plot(train_loss_history, label="Train Loss")
    plt.plot(val_loss_history, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.show()

    return model

if __name__ == "__main__":
    CONFIG = {
        "epochs": 50,
        "batch_size": 64,
        "learning_rate": 1e-3,
        "weight_decay": 1e-3,
        
        # Transformer Specs
        "d_model": 64,          # Size of internal vector
        "nhead": 8,             # Number of attention heads
        "num_layers": 2,        # Number of transformer blocks #decrease?
        "dim_feedforward": 256, # Size of MLP inside transformer - usually 4*d_model
        "dropout": 0.1,

        "rates_w": 1.0,
        "thrust_w": 1.0
    }
    model = train_model(CONFIG)