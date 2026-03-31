import torch

import sys
import os

'''
    This script is model specific and needs to be set up manualy"
    The INPUT_DIM must be matched along with the CONFIG of the loaded model!
    All needed data to do so can be found in the 'tensor_logs' file alongisde the model...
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
model.load_state_dict(torch.load(model_path, map_location='cpu'))
model.eval()

# 4. Create a dummy input matching the batch size of 1 and your input dimension
dummy_input = torch.randn(1, INPUT_DIM)

# 5. Export to ONNX
# We specify the two separate outputs so the NPU knows how to route the data
torch.onnx.export(
    model, 
    dummy_input, 
    "uav_net.onnx", 
    verbose=False, 
    opset_version=18, 
    input_names=["state_and_traj"], 
    output_names=["rates", "thrust"]
)

print("Successfully exported uav_net.onnx!")