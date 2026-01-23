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

# ===============================
#  CONSTANTS
# ===============================
DRONESTATE_SIZE = 13
VECTOR3_SIZE = 3
VECTOR4_SIZE = 4
FIXED_TRAJ_LEN = 21

class IDX:
    POS = slice(0, 3)
    ATT = slice(3, 7)
    VEL = slice(7, 10)
    OME = slice(10, 13)
    SIZE = 13

# ===============================
#  FILES CONFIGURATION
# ===============================
FOLDER_PATH = "/home/horna/nmpc_workspace/src/fast_nmpc/packages/controller_module/data"

TRAIN_FILES = [
    "dataset_1_1.5g.csv", "dataset_1_2.5g.csv", "dataset_1_3.5g.csv", "dataset_1_4.5g.csv",
    "dataset_3_1.5g.csv", "dataset_3_2.5g.csv", "dataset_3_3.5g.csv", "dataset_3_4.5g.csv",
    "dataset_4_hoverGoto.csv"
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

# --- STATS HELPERS ---
def compute_stats(tensor):
    mean = tensor.mean(dim=0)
    std = tensor.std(dim=0)
    return mean, std

def normalize_with_stats(tensor, mean, std):
    epsilon = 1e-8
    return (tensor - mean) / (std + epsilon)

def compute_min_max(tensor):
    t_min = tensor.min(dim=0)[0]
    t_max = tensor.max(dim=0)[0]
    return t_min, t_max

def normalize_to_tanh(tensor, t_min, t_max):
    epsilon = 1e-8
    numerator = tensor - t_min
    denominator = (t_max - t_min) + epsilon
    scaled_01 = numerator / denominator
    return (scaled_01 * 2) - 1

def denormalize_from_tanh(tensor, t_min, t_max):
    tensor_01 = (tensor + 1) / 2
    return tensor_01 * (t_max - t_min) + t_min

# ===============================
#  CSV LOADER
# ===============================
def load_csv_raw(filename):
    timestamps = []
    states = []
    ref_trajs = []
    out_rates = []
    thrusts = []
    
    full_path = os.path.join(FOLDER_PATH, filename)
    print(f"Loading: {filename} ...")

    with open(full_path, newline='') as csvfile:
        reader = csv.reader(csvfile)
        next(reader)

        for row in reader:
            row = [v for v in row if v]
            if not row: continue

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

    states = torch.stack(states)
    ref_trajs = torch.stack(ref_trajs)
    out_rates = torch.stack(out_rates)
    thrusts = torch.stack(thrusts)

    # Calculate Deltas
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

    return states, delta_trajs, out_rates, thrusts

def load_dataset_group(file_list):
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
    return (torch.cat(all_states), torch.cat(all_trajs), torch.cat(all_outs), torch.cat(all_thrusts))

# ===============================
#  DATASET CLASS
# ===============================
class UAVDataset(Dataset):
    def __init__(self, states, ref_trajs, out_states, thrusts):
        self.n = len(states)
        current_state_features = states[:, 3:]
        ref_trajs_flat = ref_trajs.reshape(self.n, -1)
        
        self.inputs = torch.cat([current_state_features, ref_trajs_flat], dim=1)
        self.inputs = self.inputs.reshape(self.n, -1)
        self.outputs = torch.cat([out_states, thrusts], dim=1)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return self.inputs[idx], self.outputs[idx]

# ===============================
#  MODEL
# ===============================
class UAVNet(nn.Module):
    def __init__(self, input_dim=283, hidden_layers=None, output_dim=7):
        super(UAVNet, self).__init__()
        
        if hidden_layers is None:
            hidden_layers = [128, 128, 64]

        layers = []
        in_dim = input_dim

        for h in hidden_layers:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            in_dim = h

        layers.append(nn.Linear(in_dim, output_dim))
        layers.append(nn.Tanh()) 

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# ===============================
#  TRAIN FUNCTION
# ===============================
def train_model(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    # log L1
    log_dir = f"tensor_logs/normDelta_apr/larger_dataset/nmpc_training_{datetime.datetime.now().strftime('%Y.%m.%d_%H:%M:%S_L1_Train_L2_Log')}"
    os.makedirs(log_dir, exist_ok=True)

    # 1. LOAD DATA
    print("\n--- Loading Training Data ---")
    train_states, train_trajs, train_out, train_thrust = load_dataset_group(TRAIN_FILES)
    print("\n--- Loading Validation Data ---")
    val_states, val_trajs, val_out, val_thrust = load_dataset_group(VAL_FILES)

    # 2. STATS
    print("\n--- Calculating Statistics ---")
    stat_s_mean, stat_s_std = compute_stats(train_states)
    stat_t_mean, stat_t_std = compute_stats(train_trajs)
    stat_out_min, stat_out_max = compute_min_max(train_out)
    stat_thr_min, stat_thr_max = compute_min_max(train_thrust)

    gpu_out_min = stat_out_min.to(device)
    gpu_out_max = stat_out_max.to(device)
    gpu_thr_min = stat_thr_min.to(device)
    gpu_thr_max = stat_thr_max.to(device)

    # 3. SAVE CONFIG
    stats_dict = {
        "state_mean": stat_s_mean.tolist(), "state_std": stat_s_std.tolist(),
        "traj_mean": stat_t_mean.tolist(),  "traj_std": stat_t_std.tolist(),
        "out_min": stat_out_min.tolist(), "out_max": stat_out_max.tolist(),
        "thr_min": stat_thr_min.tolist(), "thr_max": stat_thr_max.tolist(),
        "output_activation": "tanh",
        "train_loss": "L1",  # Info do configu
        "log_loss": "MSE"
    }
    with open(os.path.join(log_dir, "config.json"), "w") as f:
        json.dump(stats_dict, f, indent=4)
    with open(os.path.join(log_dir, "train_config.txt"), "w") as f:
        json.dump(cfg, f, indent=4)

    # 4. NORMALIZE
    print("\n--- Normalizing Data ---")
    train_states_norm = normalize_with_stats(train_states, stat_s_mean, stat_s_std)
    train_trajs_norm  = normalize_with_stats(train_trajs, stat_t_mean, stat_t_std)
    val_states_norm   = normalize_with_stats(val_states, stat_s_mean, stat_s_std)
    val_trajs_norm    = normalize_with_stats(val_trajs, stat_t_mean, stat_t_std)

    train_out_norm    = normalize_to_tanh(train_out, stat_out_min, stat_out_max)
    train_thrust_norm = normalize_to_tanh(train_thrust, stat_thr_min, stat_thr_max)
    val_out_norm      = normalize_to_tanh(val_out, stat_out_min, stat_out_max)
    val_thrust_norm   = normalize_to_tanh(val_thrust, stat_thr_min, stat_thr_max)

    # 5. LOADERS
    train_dataset = UAVDataset(train_states_norm, train_trajs_norm, train_out_norm, train_thrust_norm)
    val_dataset = UAVDataset(val_states_norm, val_trajs_norm, val_out_norm, val_thrust_norm)

    train_loader = DataLoader(train_dataset, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg["batch_size"], shuffle=False)

    # 6. MODEL & CRITERIONS
    model = UAVNet(
        input_dim=train_dataset.inputs.shape[1], 
        hidden_layers=cfg["hidden_layers"], 
        output_dim=train_dataset.outputs.shape[1]
    ).to(device)
    
    # 1. Criterion (zde L1 Loss)
    train_criterion = nn.L1Loss() 
    
    # 2. Criterion pro LOGOVÁNÍ (zde MSE, aby seděly grafy)
    log_criterion = nn.MSELoss()

    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["l2_reg"])
    writer = SummaryWriter(log_dir)

    # 7. TRAINING LOOP
    best_val_loss = inf
    w_out_state = cfg["rates_w"]
    w_thrust = cfg["thrust_w"]
    
    train_loss_history, val_loss_history = [], []

    for epoch in range(cfg["epochs"]):
        model.train()
        
        # Akumulátory pro LOGOVÁNÍ
        total_log_loss = 0.0
        total_log_out_state_loss = 0.0
        total_log_thrust_loss = 0.0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            y_pred = model(x)

            # Split
            pred_out_state = y_pred[:, :VECTOR3_SIZE]
            pred_thrust = y_pred[:, VECTOR3_SIZE:]
            target_out_state = y[:, :VECTOR3_SIZE]
            target_thrust = y[:, VECTOR3_SIZE:]

            # --- A) OPTIMIZACE (L1) ---
            loss_train_out = train_criterion(pred_out_state, target_out_state)
            loss_train_thrust = train_criterion(pred_thrust, target_thrust)
            loss_train = w_out_state * loss_train_out + w_thrust * loss_train_thrust
            
            loss_train.backward()
            optimizer.step()

            # --- B) LOGOVÁNÍ (L2 / MSE) ---
            with torch.no_grad():
                loss_log_out = log_criterion(pred_out_state, target_out_state)
                loss_log_thrust = log_criterion(pred_thrust, target_thrust)
                loss_log = w_out_state * loss_log_out + w_thrust * loss_log_thrust

                total_log_loss += loss_log.item()
                total_log_out_state_loss += loss_log_out.item()
                total_log_thrust_loss += loss_log_thrust.item()

        # Průměry pro grafy
        avg_train_loss = total_log_loss / len(train_loader)
        avg_out_state_loss = total_log_out_state_loss / len(train_loader)
        avg_thrust_loss = total_log_thrust_loss / len(train_loader)
        train_loss_history.append(avg_train_loss)

        # Validation (zde používáme log_criterion = MSE pro porovnání)
        model.eval()
        total_val_loss, total_val_out_state_loss, total_val_thrust_loss = 0.0, 0.0, 0.0
        total_phys_rates_loss, total_phys_thrust_loss = 0.0, 0.0
        
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                y_pred = model(x)

                pred_out_state = y_pred[:, :VECTOR3_SIZE]
                pred_thrust = y_pred[:, VECTOR3_SIZE:]
                target_out_state = y[:, :VECTOR3_SIZE]
                target_thrust = y[:, VECTOR3_SIZE:]

                # validace log_criterion (MSE), abychom viděli, zda se zlepšujeme
                loss_out_state = log_criterion(pred_out_state, target_out_state)
                loss_thrust = log_criterion(pred_thrust, target_thrust)
                loss = w_out_state * loss_out_state + w_thrust * loss_thrust

                total_val_loss += loss.item()
                total_val_out_state_loss += loss_out_state.item()
                total_val_thrust_loss += loss_thrust.item()

                # Denormalizace + chyba (MSE)
                phys_pred_rates = denormalize_from_tanh(pred_out_state, gpu_out_min, gpu_out_max)
                phys_targ_rates = denormalize_from_tanh(target_out_state, gpu_out_min, gpu_out_max)
                
                phys_pred_thrust = denormalize_from_tanh(pred_thrust, gpu_thr_min, gpu_thr_max)
                phys_targ_thrust = denormalize_from_tanh(target_thrust, gpu_thr_min, gpu_thr_max)

                total_phys_rates_loss += log_criterion(phys_pred_rates, phys_targ_rates).item()
                total_phys_thrust_loss += log_criterion(phys_pred_thrust, phys_targ_thrust).item()

        avg_val_loss = total_val_loss / len(val_loader)
        val_loss_history.append(avg_val_loss)
        
        avg_phys_rates_loss = total_phys_rates_loss / len(val_loader)
        avg_phys_thrust_loss = total_phys_thrust_loss / len(val_loader)

        # TensorBoard (Všechno MSE)
        writer.add_scalar("Loss/Train", avg_train_loss, epoch)
        writer.add_scalar("Loss/Train_OutState", avg_out_state_loss, epoch)
        writer.add_scalar("Loss/Train_Thrust", avg_thrust_loss, epoch)
        writer.add_scalar("Loss/Validation", avg_val_loss, epoch)
        writer.add_scalar("Loss/Val_OutState", avg_phys_rates_loss, epoch)
        writer.add_scalar("Loss/Val_Thrust", avg_phys_thrust_loss, epoch)

        # 
        if avg_val_loss <= best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(log_dir, "nmpc_traj_model.pth"))

        print(f"[{epoch+1}/{cfg['epochs']}] Train (MSE): {avg_train_loss:.6f} | Val (MSE): {avg_val_loss:.6f}")

    writer.close()
    
    plt.figure(figsize=(8,5))
    plt.plot(train_loss_history, label="Train Loss (MSE)")
    plt.plot(val_loss_history, label="Val Loss (MSE)")
    plt.grid(True)
    plt.legend()
    plt.show()

    return model

if __name__ == "__main__":
    CONFIG = {
        "epochs": 30,
        "batch_size": 64,
        "learning_rate": 1e-4,
        "l2_reg": 1e-4,
        "hidden_layers": [256, 256, 128],
        "rates_w": 1.0,
        "thrust_w": 1.0
    }
    model = train_model(CONFIG)

'''if __name__ == "__main__":
    CONFIG = {
        "epochs": 15,
        "batch_size": 128,
        "learning_rate": 5e-4,
        "l2_reg": 1e-4,
        "hidden_layers": [64, 64, 64, 32, 32],
        "rates_w": 100.0,
        "thrust_w": 100.0
    }
    model = train_model(CONFIG)'''