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
SEQ_LEN = FIXED_TRAJ_LEN + 1   # 1 token = drone state + 21 trajectory tokens

# ===============================
#  FILES
# ===============================
folder_path = "/home/horna/nmpc_workspace/src/fast_nmpc/packages/controller_module/data"
train_file_1_5 = folder_path + "/dataset_1_1.5g.csv"
train_file_2_5 = folder_path + "/dataset_1_2.5g.csv"
train_file_3_5 = folder_path + "/dataset_1_3.5g.csv"
train_file_4_5 = folder_path + "/dataset_1_4.5g.csv"
train_file2_1_5 = folder_path + "/dataset_3_1.5g.csv"
train_file2_2_5 = folder_path + "/dataset_3_2.5g.csv"
train_file2_3_5 = folder_path + "/dataset_3_3.5g.csv"
train_file2_4_5 = folder_path + "/dataset_3_4.5g.csv"
val_file_1_5   = folder_path + "/dataset_2_1.5g.csv"
val_file_2_5   = folder_path + "/dataset_2_2.5g.csv"
val_file_3_5   = folder_path + "/dataset_2_3.5g.csv"
val_file_4_5   = folder_path + "/dataset_2_4.5g.csv"

# ===============================
#  DRONE STATE STRUCT
# ===============================
@dataclass
class DroneStateStruct:
    pos: torch.Tensor
    quat: torch.Tensor
    vel: torch.Tensor
    omega: torch.Tensor

    @staticmethod
    def from_tensor(tensor: torch.Tensor):
        return DroneStateStruct(
            pos=tensor[0:3],
            quat=tensor[3:7],
            vel=tensor[7:10],
            omega=tensor[10:13]
        )

# ===============================
#  CSV LOADER
# ===============================
def parse_drone_state(values):
    return torch.tensor([float(v) for v in values], dtype=torch.float32)

def load_csv(filename):
    timestamps = []
    states = []
    ref_trajs = []
    out_states = []
    thrusts = []

    with open(filename, newline='') as csvfile:
        reader = csv.reader(csvfile)
        next(reader)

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

            out_state = parse_drone_state(row[idx: idx + VECTOR3_SIZE])
            idx += VECTOR3_SIZE
            thrust = parse_drone_state(row[idx: idx + VECTOR4_SIZE])

            timestamps.append(timestamp)
            states.append(state)
            ref_trajs.append(traj)
            out_states.append(out_state)
            thrusts.append(thrust)

    timestamps = torch.tensor(timestamps, dtype=torch.float32)
    states = torch.stack(states)
    ref_trajs = torch.stack(ref_trajs)
    out_states = torch.stack(out_states)
    thrusts = torch.stack(thrusts)

    return timestamps, states, ref_trajs, out_states, thrusts

# ===============================
#  DATASET
# ===============================
class UAVDataset(Dataset):
    def __init__(self, states, ref_trajs, out_states, thrusts):
        self.tokens = torch.cat([states.unsqueeze(1), ref_trajs], dim=1)  # precompute
        self.targets = torch.cat([out_states, thrusts], dim=1)

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, idx):
        return self.tokens[idx], self.targets[idx]

# ===============================
#  TRANSFORMER MODEL
# ===============================
class UAVTransformer(nn.Module):
    def __init__(self, hidden_dim=128, num_layers=4, num_heads=4, dropout=0.1, output_dim=7):
        super().__init__()

        self.token_dim = DRONESTATE_SIZE  # each token is 13 floats

        self.input_proj = nn.Linear(self.token_dim, hidden_dim)

        self.pos_embed = nn.Parameter(torch.zeros(1, SEQ_LEN, hidden_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, tokens):
        # tokens: (B, 22, 13)
        x = self.input_proj(tokens) + self.pos_embed
        enc = self.encoder(x)
        cls_token = enc[:, 0]  # (B, hidden)
        return self.head(cls_token)

# ===============================
#  TRAINING
# ===============================
def train_model(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training on:", device)

    # Load datasets
    t0 = time.time()

    def L(fn):
        return load_csv(fn)

    train_sets = [L(train_file_1_5), L(train_file_2_5), L(train_file_3_5), L(train_file_4_5),
                  L(train_file2_1_5), L(train_file2_2_5), L(train_file2_3_5), L(train_file2_4_5)]

    val_sets = [L(val_file_1_5), L(val_file_2_5), L(val_file_3_5), L(val_file_4_5)]

    print("All loaded in:", time.time() - t0)

    # TensorBoard
    log_dir = "tensor_logs/transformer/" + datetime.datetime.now().strftime("%Y.%m.%d_%H:%M:%S")
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "config.txt"), "w") as f:
        f.write(json.dumps(CONFIG, indent=4))
    writer = SummaryWriter(log_dir)

    # Combine datasets
    train_dataset = UAVDataset(
        torch.cat([s[1] for s in train_sets]),
        torch.cat([s[2] for s in train_sets]),
        torch.cat([s[3] for s in train_sets]),
        torch.cat([s[4] for s in train_sets])
    )
    val_dataset = UAVDataset(
        torch.cat([s[1] for s in val_sets]),
        torch.cat([s[2] for s in val_sets]),
        torch.cat([s[3] for s in val_sets]),
        torch.cat([s[4] for s in val_sets])
    )

    train_loader = DataLoader(train_dataset, batch_size=cfg["batch_size"],shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg["batch_size"])

    model = UAVTransformer(
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        num_heads=cfg["num_heads"],
        dropout=0.1,
        output_dim=7
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["l2_reg"])

    w_out = cfg["rates_w"]
    w_thr = cfg["thrust_w"]

    best_val = inf
    train_loss_hist, val_loss_hist = [], []

    # No graph, the transformer model brakes it :'(
    '''try:
        dummy = torch.randn(1, SEQ_LEN, DRONESTATE_SIZE).to(device)
        writer.add_graph(model, dummy)
    except Exception as e:
        print("Graph tracing failed (normal for Transformers):", e)
    '''
    for epoch in range(cfg["epochs"]):
        model.train()
        total_loss = 0
        total_out_state_loss = 0.0   # <-- initialize
        total_thrust_loss = 0.0      # <-- initialize

        for tokens, targets in train_loader:
            tokens = tokens.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            y = model(tokens)

            pred_out = y[:, :3]
            pred_thr = y[:, 3:]
            tgt_out = targets[:, :3]
            tgt_thr = targets[:, 3:]

            loss_out = criterion(pred_out, tgt_out)
            loss_thr = criterion(pred_thr, tgt_thr)
            loss = w_out * loss_out + w_thr * loss_thr

            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_out_state_loss += loss_out.item()
            total_thrust_loss += loss_thr.item()

        avg_train = total_loss / len(train_loader)
        avg_out_state_loss = total_out_state_loss / len(train_loader)
        avg_thrust_loss = total_thrust_loss / len(train_loader)
        train_loss_hist.append(avg_train)

        # Validation
        model.eval()
        total_val = 0
        total_val_out_state_loss = 0.0  # <-- initialize
        total_val_thrust_loss = 0.0     # <-- initialize

        with torch.no_grad():
            for tokens, targets in val_loader:
                tokens = tokens.to(device)
                targets = targets.to(device)
                y = model(tokens)

                pred_out = y[:, :3]
                pred_thr = y[:, 3:]
                tgt_out = targets[:, :3]
                tgt_thr = targets[:, 3:]

                loss_out_state = criterion(pred_out, tgt_out)
                loss_thrust = criterion(pred_thr, tgt_thr)

                loss = w_out * loss_out_state + w_thr * loss_thrust
                total_val += loss.item()
                total_val_out_state_loss += loss_out_state.item()
                total_val_thrust_loss += loss_thrust.item()
                

        avg_val = total_val / len(val_loader)
        avg_val_out_state_loss = total_val_out_state_loss / len(val_loader)
        avg_val_thrust_loss = total_val_thrust_loss / len(val_loader)
        val_loss_hist.append(avg_val)

        writer.add_scalar("Loss/Train", avg_train, epoch)
        writer.add_scalar("Loss/Train_OutState", avg_out_state_loss, epoch)
        writer.add_scalar("Loss/Train_Thrust", avg_thrust_loss, epoch)
        writer.add_scalar("Loss/Validation", avg_val, epoch)
        writer.add_scalar("Loss/Val_OutState", avg_val_out_state_loss, epoch)
        writer.add_scalar("Loss/Val_Thrust", avg_val_thrust_loss, epoch)

        if avg_val < best_val:
            best_val = avg_val
            torch.save(model.state_dict(), log_dir + "/best_model.pth")

        if epoch % 2 == 0:
            print(f"[{epoch}/{cfg['epochs']}] train={avg_train:.6f}, val={avg_val:.6f}")

    writer.close()
    torch.save(model.state_dict(), "nmpc_traj_model_transformer.pth")

    # Plot
    plt.plot(train_loss_hist, label="train")
    plt.plot(val_loss_hist, label="val")
    plt.legend()
    plt.grid()
    plt.show()

    return model

# ===============================
#  MAIN
# ===============================
if __name__ == "__main__":
    CONFIG = {
    "epochs": 20,
    "batch_size": 256,
    "learning_rate": 0.001,
    "l2_reg": 0.001,

    "hidden_dim": 128,
    "num_layers": 5,
    "num_heads": 4,

    "rates_w": 10.0,
    "thrust_w": 1.0
    }
    train_model(CONFIG)
