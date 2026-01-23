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
train_file3_hover = folder_path + "/dataset_4_hoverGoto.csv"
val_file_1_5   = folder_path + "/dataset_2_1.5g.csv"
val_file_2_5   = folder_path + "/dataset_2_2.5g.csv"
val_file_3_5   = folder_path + "/dataset_2_3.5g.csv"
val_file_4_5   = folder_path + "/dataset_2_4.5g.csv"

# ===============================
#  DATA STRUCT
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
#  DATASET CLASS
# ===============================
class UAVDataset(Dataset):
    def __init__(self, states, ref_trajs, out_states, thrusts):
        self.n = len(states)
        # Flatten trajectory + state as input
        self.inputs = torch.cat([states.unsqueeze(1), ref_trajs], dim=1).reshape(self.n, -1)
        self.outputs = torch.cat([out_states, thrusts], dim=1)  # (N, 7)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return self.inputs[idx], self.outputs[idx]

# ===============================
#  MODEL
# ===============================
class UAVNet(nn.Module):
    def __init__(self, input_dim=286, hidden_layers=None, output_dim=7):
        super(UAVNet, self).__init__()
        if hidden_layers is None:
            hidden_layers = [128, 128, 64]

        layers = []
        in_dim = input_dim
        for h in hidden_layers:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.GELU())
            in_dim = h
        layers.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# ===============================
#  TRAIN FUNCTION
# ===============================
def train_model(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    best_val_loss = inf

    # Load datasets
    load_start = time.time()

    # 1
    t0 = time.time()
    train_ts, train_states, train_trajs, train_out, train_thrust = load_csv(train_file_1_5)
    print("First train dataset loaded, took: ", time.time() - t0)
    print("Total time so far: ", time.time() - load_start)

    # 2
    t0 = time.time()
    train_ts2, train_states2, train_trajs2, train_out2, train_thrust2 = load_csv(train_file_2_5)
    print("Second train dataset loaded, took: ", time.time() - t0)
    print("Total time so far: ", time.time() - load_start)

    # 3
    t0 = time.time()
    train_ts3, train_states3, train_trajs3, train_out3, train_thrust3 = load_csv(train_file_3_5)
    print("Third train dataset loaded, took: ", time.time() - t0)
    print("Total time so far: ", time.time() - load_start)

    # 4
    t0 = time.time()
    train_ts4, train_states4, train_trajs4, train_out4, train_thrust4 = load_csv(train_file_4_5)
    print("Fourth train dataset loaded, took: ", time.time() - t0)
    print("Total time so far: ", time.time() - load_start)

    # 5
    t0 = time.time()
    train_ts5, train_states5, train_trajs5, train_out5, train_thrust5 = load_csv(train_file2_1_5)
    print("Fifth train dataset loaded, took: ", time.time() - t0)
    print("Total time so far: ", time.time() - load_start)

    # 6
    t0 = time.time()
    train_ts6, train_states6, train_trajs6, train_out6, train_thrust6 = load_csv(train_file2_2_5)
    print("Sixth train dataset loaded, took: ", time.time() - t0)
    print("Total time so far: ", time.time() - load_start)

    # 7
    t0 = time.time()
    train_ts7, train_states7, train_trajs7, train_out7, train_thrust7 = load_csv(train_file2_3_5)
    print("Seventh train dataset loaded, took: ", time.time() - t0)
    print("Total time so far: ", time.time() - load_start)

    # 8
    t0 = time.time()
    train_ts8, train_states8, train_trajs8, train_out8, train_thrust8 = load_csv(train_file2_4_5)
    print("Eighth train dataset loaded, took: ", time.time() - t0)
    print("Total time so far: ", time.time() - load_start)

    t0 = time.time()
    train_ts9, train_states9, train_trajs9, train_out9, train_thrust9 = load_csv(train_file3_hover)
    print("Nineth train dataset loaded, took: ", time.time() - t0)
    print("Total time so far: ", time.time() - load_start)

    # Validation datasets
    t0 = time.time()
    val_ts, val_states, val_trajs, val_out, val_thrust = load_csv(val_file_1_5)
    print("First validation dataset loaded, took: ", time.time() - t0)
    print("Total time so far: ", time.time() - load_start)

    t0 = time.time()
    val_ts2, val_states2, val_trajs2, val_out2, val_thrust2 = load_csv(val_file_2_5)
    print("Second validation dataset loaded, took: ", time.time() - t0)
    print("Total time so far: ", time.time() - load_start)

    t0 = time.time()
    val_ts3, val_states3, val_trajs3, val_out3, val_thrust3 = load_csv(val_file_3_5)
    print("Third validation dataset loaded, took: ", time.time() - t0)
    print("Total time so far: ", time.time() - load_start)

    t0 = time.time()
    val_ts4, val_states4, val_trajs4, val_out4, val_thrust4 = load_csv(val_file_4_5)
    print("Fourth validation dataset loaded, took: ", time.time() - t0)
    print("Total time so far: ", time.time() - load_start)

    print("All datasets loaded in total: ", time.time() - load_start)

    # TensorBoard writer
    log_dir = "tensor_logs/naive_apr/larger_dataset/nmpc_training_" + datetime.datetime.now().strftime("%Y.%m.%d_%H:%M:%S_GELU")
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "config.txt"), "w") as f: #save the current config into a txt file
        f.write(json.dumps(CONFIG, indent=4))
    writer = SummaryWriter(log_dir)
    print(f"TensorBoard logs will be saved to: {log_dir}")

    train_dataset = UAVDataset(
        torch.cat([train_states, train_states2, train_states3, train_states4, train_states5, train_states6, train_states7, train_states8, train_states9]),
        torch.cat([train_trajs, train_trajs2, train_trajs3, train_trajs4, train_trajs5, train_trajs6, train_trajs7, train_trajs8, train_trajs9]),
        torch.cat([train_out, train_out2, train_out3, train_out4, train_out5, train_out6, train_out7, train_out8, train_out9]),
        torch.cat([train_thrust, train_thrust2, train_thrust3, train_thrust4, train_thrust5, train_thrust6, train_thrust7, train_thrust8, train_thrust9])
    )
    val_dataset = UAVDataset(
        torch.cat([val_states, val_states2, val_states3, val_states4]),
        torch.cat([val_trajs, val_trajs2, val_trajs3, val_trajs4]),
        torch.cat([val_out, val_out2, val_out3, val_out4]),
        torch.cat([val_thrust, val_thrust2, val_thrust3, val_thrust4])
    )

    train_loader = DataLoader(train_dataset, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg["batch_size"], shuffle=False)

    model = UAVNet(input_dim=train_dataset.inputs.shape[1], hidden_layers=cfg["hidden_layers"], output_dim=train_dataset.outputs.shape[1]).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["l2_reg"])

    # Dummy input for graph
    dummy_input = torch.randn(1, train_dataset.inputs.shape[1]).to(device)
    writer.add_graph(model, dummy_input)

    # Loss weights
    w_out_state = cfg["rates_w"]
    w_thrust = cfg["thrust_w"]

    train_loss_history, val_loss_history = [], []

    for epoch in range(cfg["epochs"]):
        model.train()
        total_loss, total_out_state_loss, total_thrust_loss = 0.0, 0.0, 0.0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            y_pred = model(x)

            # Split outputs: first 3 = out_state, last 4 = thrust
            pred_out_state = y_pred[:, :VECTOR3_SIZE]
            pred_thrust = y_pred[:, VECTOR3_SIZE:]
            target_out_state = y[:, :VECTOR3_SIZE]
            target_thrust = y[:, VECTOR3_SIZE:]

            # Compute losses
            loss_out_state = criterion(pred_out_state, target_out_state)
            loss_thrust = criterion(pred_thrust, target_thrust)
            loss = w_out_state * loss_out_state + w_thrust * loss_thrust

            loss.backward()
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
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                y_pred = model(x)

                pred_out_state = y_pred[:, :VECTOR3_SIZE]
                pred_thrust = y_pred[:, VECTOR3_SIZE:]
                target_out_state = y[:, :VECTOR3_SIZE]
                target_thrust = y[:, VECTOR3_SIZE:]

                loss_out_state = criterion(pred_out_state, target_out_state)
                loss_thrust = criterion(pred_thrust, target_thrust)
                loss = w_out_state * loss_out_state + w_thrust * loss_thrust

                total_val_loss += loss.item()
                total_val_out_state_loss += loss_out_state.item()
                total_val_thrust_loss += loss_thrust.item()

        avg_val_loss = total_val_loss / len(val_loader)
        avg_val_out_state_loss = total_val_out_state_loss / len(val_loader)
        avg_val_thrust_loss = total_val_thrust_loss / len(val_loader)
        val_loss_history.append(avg_val_loss)

        # TensorBoard logging
        writer.add_scalar("Loss/Train", avg_train_loss, epoch)
        writer.add_scalar("Loss/Train_OutState", avg_out_state_loss, epoch)
        writer.add_scalar("Loss/Train_Thrust", avg_thrust_loss, epoch)
        writer.add_scalar("Loss/Validation", avg_val_loss, epoch)
        writer.add_scalar("Loss/Val_OutState", avg_val_out_state_loss, epoch)
        writer.add_scalar("Loss/Val_Thrust", avg_val_thrust_loss, epoch)

        if (avg_val_loss < best_val_loss):
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), log_dir + "/nmpc_traj_model.pth")


        if epoch % 5 == 0 or epoch == cfg["epochs"] - 1:
            print(f"[{epoch+1}/{cfg['epochs']}] Train Loss: {avg_train_loss:.6f} (Rates:{avg_out_state_loss:.6f}, Thrust:{avg_thrust_loss:.6f}) | Val Loss: {avg_val_loss:.6f} (Rates:{avg_val_out_state_loss:.6f}, Thrust:{avg_val_thrust_loss:.6f})")
        

    writer.close()

    torch.save(model.state_dict(), "nmpc_traj_model.pth")
    print("Model saved to 'nmpc_traj_model.pth'")

    # Plot total loss
    plt.figure(figsize=(8,5))
    plt.plot(train_loss_history, label="Train Loss")
    plt.plot(val_loss_history, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.grid(True)
    plt.show()

    return model

# ===============================
#  MAIN
# ===============================
if __name__ == "__main__":
    CONFIG = {
        "epochs": 30,
        "batch_size": 16,
        "learning_rate": 1e-4,
        "l2_reg": 1e-3,
        "hidden_layers": [256, 256, 256],
        "rates_w": 10.0,
        "thrust_w": 1.0
    }
    model = train_model(CONFIG)

'''best configs so far:
CONFIG = {
        "epochs": 30,
        "batch_size": 16,
        "learning_rate": 1e-4,
        "l2_reg": 1e-3,
        "hidden_layers": [256, 128, 128],
        "rates_w": 10.0,
        "thrust_w": 1.0
    }'''