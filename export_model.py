import torch
from train_faster import UAVNet


##MUST BE CHANGED TO FIT THE CURRENT STRUCTURE!!
CONFIG = {
    "hidden_layers": [32, 32, 16]
}
##################################################

# vytvoření modelu se správnou strukturou
model = UAVNet(hidden_layers=CONFIG["hidden_layers"])

# načtení stavu
model.load_state_dict(torch.load("uavnet_fast.pth"))
model.eval()

# Scriptování a uložení
scripted_model = torch.jit.script(model)
scripted_model.save("uavnet_scripted_2.pt")