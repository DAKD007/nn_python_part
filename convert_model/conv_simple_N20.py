'''import torch
import sys
import os
import onnx
from onnxsim import simplify

'''
    #This script is model specific and needs to be set up manualy"
    #The INPUT_DIM must be matched along with the CONFIG of the loaded model!
    #All needed data to do so can be found in the 'tensor_logs' file alongisde the model...
'''


# Get the parent directory of this script and add it to the Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

# Import your exact model class from your training script
from working_train_scripts.N20.train_MLP_simple import UAVNet

# 1. Define the exact dimensions from your training script
# current_state_features (15 - 3 pos) = 12
# ref_trajs_flat (21 steps * 15 features) = 315
# Total input = 327
INPUT_DIM = 327

# Match the configuration used in your __main__ block
CONFIG = {
    "hidden_layers": [400, 400, 300, 300],
    "head_dims_denom": 2
}

# 2. Instantiate the model
model = UAVNet(
    input_dim=INPUT_DIM, 
    hidden_layers=CONFIG["hidden_layers"], 
    head_dim_denom=CONFIG["head_dims_denom"]
)

# 3. Load your trained weights (Update the path to your actual .pth file)
model_path = "nmpc_traj_model.pth"
model.load_state_dict(torch.load(model_path, weights_only=True, map_location='cpu'))
model.eval()

# 4. Create a dummy input matching the batch size of 1 and your input dimension
dummy_input = torch.randn(1, INPUT_DIM)

# 5. Export to ONNX (Use Opset 18 to avoid PyTorch downgrade bugs)
temp_onnx_name = "temp_uav_net.onnx"
final_onnx_name = "uav_net_simp.onnx"

torch.onnx.export(
    model, 
    dummy_input, 
    temp_onnx_name, 
    verbose=False, 
    opset_version=18, 
    input_names=["state_and_traj"], 
    output_names=["rates", "thrust"]
)

print(f"Exported raw model to {temp_onnx_name} (Opset 18).")

# 6. Run ONNX Simplifier
print("Simplifying the ONNX model for the NPU...")
model_onnx = onnx.load(temp_onnx_name)
model_simp, check = simplify(model_onnx)

if check:
    onnx.save(model_simp, final_onnx_name)
    print(f"Success! Saved simplified model to {final_onnx_name}.")
    
    # Clean up the temporary files
    if os.path.exists(temp_onnx_name):
        os.remove(temp_onnx_name)
    
    # PyTorch sometimes generates an external weights file, delete that too
    temp_data_name = temp_onnx_name + ".data"
    if os.path.exists(temp_data_name):
        os.remove(temp_data_name)
else:
    print("Warning: Simplified model could not be validated.")'''


import torch
import torch.nn as nn
import sys
import os
import onnx
from onnxsim import simplify

# Get the parent directory of this script and add it to the Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

# Import your exact model class from your training script
from working_train_scripts.N20.train_MLP_simple import UAVNet

# ==========================================
# 1. CREATE THE EXPORT WRAPPER
# ==========================================
class ExportableUAVNet(nn.Module):
    def __init__(self, trained_model):
        super().__init__()
        self.model = trained_model.cpu()

    def forward(self, observation):
        rates, thrust = self.model(observation)
        return rates, thrust

# ==========================================
# 2. SETUP DIMENSIONS & CONFIG
# ==========================================
INPUT_DIM = 327
CONFIG = {
    "hidden_layers": [400, 400, 300, 300],
    "head_dims_denom": 2
}

base_model = UAVNet(
    input_dim=INPUT_DIM, 
    hidden_layers=CONFIG["hidden_layers"], 
    head_dim_denom=CONFIG["head_dims_denom"]
)

model_path = "nmpc_traj_model.pth"
base_model.load_state_dict(torch.load(model_path, weights_only=True, map_location='cpu'))
base_model.eval()

exportable = ExportableUAVNet(base_model)
exportable.eval()

# ==========================================
# 3. EXPORT TO ONNX (Opset 18 -> Simplify)
# ==========================================
# Use ones to prevent wild outlier generation during tracing
dummy_input = torch.ones(1, INPUT_DIM).cpu()

temp_onnx_name = "temp_uav_net.onnx"
final_onnx_name = "uav_net_simp.onnx"

print("Exporting raw model to Opset 18...")
torch.onnx.export(
    exportable, 
    dummy_input, 
    temp_onnx_name, 
    verbose=False, 
    opset_version=11, 
    input_names=["state_and_traj"], 
    output_names=["rates", "thrust"]
)

print("Running ONNX Simplifier to remove Identity nodes...")
model_onnx = onnx.load(temp_onnx_name)
model_simp, check = simplify(model_onnx)

if check:
    onnx.save(model_simp, final_onnx_name)
    print(f"Success! Saved simplified model to {final_onnx_name}.")
    
    # Cleanup temps
    if os.path.exists(temp_onnx_name):
        os.remove(temp_onnx_name)
    if os.path.exists(temp_onnx_name + ".data"):
        os.remove(temp_onnx_name + ".data")
else:
    print("Warning: Simplified model could not be validated.")