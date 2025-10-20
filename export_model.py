import torch
from nn_train_1 import UAVNet


##MUST BE CHANGED TO FIT THE CURRENT STRUCTURE!!
CONFIG = {
    "hidden_layers": [64, 512, 512, 256, 64]
}
##################################################

# vytvoření modelu se správnou strukturou
model = UAVNet(hidden_layers=CONFIG["hidden_layers"])

# načtení stavu
model.load_state_dict(torch.load("uavnet.pth"))
model.eval()

# Scriptování a uložení
scripted_model = torch.jit.script(model)
scripted_model.save("uavnet_scripted.pt")