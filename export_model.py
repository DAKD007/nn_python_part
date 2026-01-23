import torch
#from train_faster import UAVNet
from train_nmpc_1_GELU import UAVNet


##MUST BE CHANGED TO FIT THE CURRENT STRUCTURE!!
CONFIG = {
    "hidden_layers": [256, 128, 128]
}
##################################################

# vytvoření modelu se správnou strukturou
model = UAVNet(hidden_layers=CONFIG["hidden_layers"])

# načtení stavu
model.load_state_dict(torch.load("gelu_model.pth"))
model.eval()

# Scriptování a uložení
scripted_model = torch.jit.script(model)
scripted_model.save("gelu_model.pt")