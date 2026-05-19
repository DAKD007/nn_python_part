import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import utils
import datetime

folder_path = "/home/horna/catkin_ws/src/my_controller/data/"
train_dataset_file = "dataset.csv"
val_dataset_file = "dataset1.csv"
train_path = folder_path + train_dataset_file
val_path = folder_path + val_dataset_file


# ===============================
#  KONFIGURATION
# ===============================
CONFIG = {
    "epochs": 50, #200
    "batch_size": 128, #1024
    "learning_rate": 1e-5, #1e-5
    "l2_reg": 1e-3, #1e-3/1e-2
    "hidden_layers": [64, 512, 512, 256, 64] #[64, 512, 512, 256, 64]
}


# ===============================
#  MODEL
# ===============================
class UAVNet(nn.Module):
    def __init__(self, input_dim=7, hidden_layers=None, output_dim=3):
        super(UAVNet, self).__init__()
        if hidden_layers is None:
            print("No hidden layers added!")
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
#  DATASET
# ===============================
class UAVDataset(Dataset):
    def __init__(self, data, device):
        self.data = data
        self.device = device

    def __len__(self):
        return len(self.data.timestamp)

    def __getitem__(self, idx):
        vel = self.data.velocity_commands[idx]
        diff_vec = utils.vector_dif(self.data.reference[idx], self.data.uav_state[idx], self.device)
        acc = self.data.acc_output[idx]
        return vel, diff_vec, acc


# ===============================
#  TRAIN FUNCTION
# ===============================
def train_model(cfg):
    device = "cpu"  # CPU for shorter testing
    #device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Trénuji na zařízení: {device}")

    # Load training and validation data
    train_data = utils.load_data(train_path, device)
    val_data = utils.load_data(val_path, device)

    train_dataset = UAVDataset(train_data, device)
    val_dataset = UAVDataset(val_data, device)

    train_loader = DataLoader(train_dataset, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg["batch_size"], shuffle=False)

    #print("Max acc cmnd: " + str(torch.max(train_dataset.data.acc_output)))
    #print("Min acc cmnd: " + str(torch.min(train_dataset.data.acc_output)))


    model = UAVNet(
        input_dim=7,
        hidden_layers=cfg["hidden_layers"],
        output_dim=train_data.acc_output.shape[1]
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["l2_reg"])

    # History for plotting
    train_loss_history, train_acc_history = [], []
    val_loss_history, val_acc_history = [], []

    for epoch in range(cfg["epochs"]):
        print(f"Training - epoch {epoch + 1} out of {cfg['epochs']}, current time: {datetime.datetime.now()}")

        # ========== TRAINING ==========
        model.train()
        total_loss, total_acc = 0.0, 0.0
        for vel, diff_vec, acc_true in train_loader:
            optimizer.zero_grad()
            acc_pred = model(vel, diff_vec)
            loss = criterion(acc_pred, acc_true)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_acc += torch.mean((acc_pred - acc_true) ** 2).item()

        avg_train_loss = total_loss / len(train_loader)
        avg_train_acc = total_acc / len(train_loader)
        train_loss_history.append(avg_train_loss)
        train_acc_history.append(avg_train_acc)

        # ========== VALIDATION ==========
        model.eval()
        total_val_loss, total_val_acc = 0.0, 0.0
        with torch.no_grad():
            for vel, diff_vec, acc_true in val_loader:
                acc_pred = model(vel, diff_vec)
                loss = criterion(acc_pred, acc_true)
                total_val_loss += loss.item()
                total_val_acc += torch.mean((acc_pred - acc_true) ** 2).item()

        avg_val_loss = total_val_loss / len(val_loader)
        avg_val_acc = total_val_acc / len(val_loader)
        val_loss_history.append(avg_val_loss)
        val_acc_history.append(avg_val_acc)

        if epoch % 10 == 0 or epoch == cfg["epochs"] - 1:
            print(f"Epoch {epoch:03d} | "
                  f"Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f} | "
                  f"Train MSE: {avg_train_acc:.6f}, Val MSE: {avg_val_acc:.6f}")

    #  Save model
    torch.save(model.state_dict(), "uavnet.pth")
    print("Model saved as 'uavnet.pth'")

    #  Graph
    plt.figure(figsize=(12, 5))

    # Loss
    #plt.subplot(1, 2, 1)
    plt.plot(train_loss_history, label="Training Loss")
    plt.plot(val_loss_history, label="Validation Loss")
    plt.title("Loss over Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss [-]")
    plt.legend()
    plt.grid(True)

    # Accuracy (MSE)
    #plt.subplot(1, 2, 2)
    #plt.plot(train_acc_history, label="Train MSE")
    #plt.plot(val_acc_history, label="Val MSE")
    #plt.title("Predikční chyba (MSE) vs Epoch")
    #plt.xlabel("Epoch")
    #plt.ylabel("MSE")
    #plt.legend()
    #plt.grid(True)

    #plt.tight_layout()
    plt.show()

    return model


# ===============================
#  RUN
# ===============================
if __name__ == "__main__":
    model = train_model(CONFIG)
