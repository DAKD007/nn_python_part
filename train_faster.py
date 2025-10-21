import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import utils
import datetime

# ===============================
# 📁 DATA
# ===============================
folder_path = "/home/horna/catkin_ws/src/my_controller/data/"
train_dataset_file1 = "dataset.csv"
val_dataset_file1 = "dataset1.csv"
train_dataset_file2 = "dataset_speed.csv"
train_dataset_file3 = "dataset_speed2.csv"
val_dataset_file2 = "dataset_speed1.csv"


# ===============================
# 🔧 KONFIGURACE
# ===============================
CONFIG = {
    "epochs": 30, 
    "batch_size": 512,
    "learning_rate": 4e-3,
    "l2_reg": 1e-1,
    "hidden_layers": [32, 32, 16]
}


'''CONFIG = {
    "epochs": 30, 
    "batch_size": 512,
    "learning_rate": 4e-3,
    "l2_reg": 1e-1,
    "hidden_layers": [32, 32, 16]
}
Train MSE: 0.263560, Val MSE: 0.276857
'''

'''CONFIG = {
    "epochs": 30, 
    "batch_size": 128,
    "learning_rate": 1e-3,
    "l2_reg": 2e-1,
    "hidden_layers": [32, 32, 16] #[64, 512, 512, 256, 64]
}
Train MSE: 0.273266, Val MSE: 0.293786'''

# ===============================
# 🧠 MODEL
# ===============================
class UAVNet(nn.Module):
    def __init__(self, input_dim=7, hidden_layers=None, output_dim=3):
        super(UAVNet, self).__init__()
        if hidden_layers is None:
            hidden_layers = [64, 64]

        layers = []
        in_dim = input_dim
        for h in hidden_layers:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            in_dim = h

        layers.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, velocity_commands, diff_vec):
        vel = velocity_commands.unsqueeze(-1)
        x = torch.cat([vel, diff_vec], dim=1)
        return self.net(x)


# ===============================
# 📦 DATASET
# ===============================
class UAVDataset(Dataset):
    def __init__(self, data):
        # předpočítej diff_vec (GPU-akcelerovaně)
        self.vel = data.velocity_commands
        self.acc = data.acc_output
        self.diff_vec = data.reference - data.uav_state  # ekvivalent vector_dif()
        self.n = len(self.vel)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return self.vel[idx], self.diff_vec[idx], self.acc[idx]


# ===============================
# 🚀 TRAIN FUNKCE
# ===============================
def train_model(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"📡 Trénuji na zařízení: {device}")

    # Načtení dat
    train_data_1 = utils.load_data(folder_path + train_dataset_file1, device)
    train_data_2 = utils.load_data(folder_path + train_dataset_file2, device)
    train_data_3 = utils.load_data(folder_path + train_dataset_file3, device)
    val_data_1 = utils.load_data(folder_path + val_dataset_file1, device)
    val_data_2 = utils.load_data(folder_path + val_dataset_file2, device)

    # Spojení datasetů (pomocí torch.cat)
    train_data = utils.UAVData(
        timestamp=torch.cat([train_data_1.timestamp, train_data_2.timestamp, train_data_3.timestamp]),
        velocity_commands=torch.cat([train_data_1.velocity_commands, train_data_2.velocity_commands, train_data_3.velocity_commands]),
        reference=torch.cat([train_data_1.reference, train_data_2.reference, train_data_3.reference]),
        uav_state=torch.cat([train_data_1.uav_state, train_data_2.uav_state, train_data_3.uav_state]),
        acc_output=torch.cat([train_data_1.acc_output, train_data_2.acc_output, train_data_3.acc_output])
    )

    val_data = utils.UAVData(
        timestamp=torch.cat([val_data_1.timestamp, val_data_2.timestamp]),
        velocity_commands=torch.cat([val_data_1.velocity_commands, val_data_2.velocity_commands]),
        reference=torch.cat([val_data_1.reference, val_data_2.reference]),
        uav_state=torch.cat([val_data_1.uav_state, val_data_2.uav_state]),
        acc_output=torch.cat([val_data_1.acc_output, val_data_2.acc_output])
    )

    train_dataset = UAVDataset(train_data)
    val_dataset = UAVDataset(val_data)

    train_loader = DataLoader(train_dataset, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg["batch_size"], shuffle=False)

    model = UAVNet(
        input_dim=7,
        hidden_layers=cfg["hidden_layers"],
        output_dim=train_data.acc_output.shape[1]
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["l2_reg"])

    '''# historie pro graf
    train_loss_history, val_loss_history = [], []
    train_acc_history, val_acc_history = [], []

    for epoch in range(cfg["epochs"]):
        print(f"Training - epoch {epoch + 1} out of {cfg['epochs']}, current time: {datetime.datetime.now()}")
        model.train()
        total_loss = 0.0

        for vel, diff_vec, acc_true in train_loader:
            optimizer.zero_grad()
            acc_pred = model(vel, diff_vec)
            loss = criterion(acc_pred, acc_true)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)
        train_loss_history.append(avg_train_loss)

        # ===== VALIDACE =====
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for vel, diff_vec, acc_true in val_loader:
                acc_pred = model(vel, diff_vec)
                loss = criterion(acc_pred, acc_true)
                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(val_loader)
        val_loss_history.append(avg_val_loss)

        if epoch % 10 == 0 or epoch == cfg["epochs"] - 1:
            print(f"[{epoch:03d}/{cfg['epochs']}] Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")'''
    train_loss_history, val_loss_history = [], []
    train_acc_history, val_acc_history = [], []

    for epoch in range(cfg["epochs"]):
        print(f"Training - epoch {epoch + 1} out of {cfg['epochs']}, current time: {datetime.datetime.now()}")
        model.train()
        total_loss = 0.0
        total_mse = 0.0

        for vel, diff_vec, acc_true in train_loader:
            optimizer.zero_grad()
            acc_pred = model(vel, diff_vec)
            loss = criterion(acc_pred, acc_true)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_mse += torch.mean((acc_pred - acc_true) ** 2).item()  # MSE jako "accuracy"

        avg_train_loss = total_loss / len(train_loader)
        avg_train_mse = total_mse / len(train_loader)
        train_loss_history.append(avg_train_loss)
        train_acc_history.append(avg_train_mse)

        # ===== VALIDACE =====
        model.eval()
        total_val_loss = 0.0
        total_val_mse = 0.0
        with torch.no_grad():
            for vel, diff_vec, acc_true in val_loader:
                acc_pred = model(vel, diff_vec)
                loss = criterion(acc_pred, acc_true)
                total_val_loss += loss.item()
                total_val_mse += torch.mean((acc_pred - acc_true) ** 2).item()

        avg_val_loss = total_val_loss / len(val_loader)
        avg_val_mse = total_val_mse / len(val_loader)
        val_loss_history.append(avg_val_loss)
        val_acc_history.append(avg_val_mse)

        if epoch % 5 == 0 or epoch == cfg["epochs"] - 1:
            print(f"[{epoch:03d}/{cfg['epochs']}] "
                f"Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f} | "
                f"Train MSE: {avg_train_mse:.6f}, Val MSE: {avg_val_mse:.6f}")

    # ✅ uložit model
    torch.save(model.state_dict(), "uavnet_fast.pth")
    print("✅ Model uložen do 'uavnet_fast.pth'")

    # 📊 Graf
    plt.figure(figsize=(12, 5))

    # Loss
    plt.subplot(1, 2, 1)
    plt.plot(train_loss_history, label="Train Loss")
    plt.plot(val_loss_history, label="Val Loss")
    plt.title("Loss vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.grid(True)

    # Accuracy (MSE)
    plt.subplot(1, 2, 2)
    plt.plot(train_acc_history, label="Train MSE")
    plt.plot(val_acc_history, label="Val MSE")
    plt.title("Predikční chyba (MSE) vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    return model


# ===============================
# 🧩 MAIN
# ===============================
if __name__ == "__main__":
    model = train_model(CONFIG)
