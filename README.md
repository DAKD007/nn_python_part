## Training scripts, helpers and visualiser connected to NMPC Approximation and Finite-Horizon LQR Approximation
 To use the scripts inside this repository, it is advised to install Pytorch, SciPy, and PyPlot in advance.

 There is also a standard requirements.txt file, though it is not really recommended to use as it contains a lot of not utilized libraries and serves mostly for version compatibility check.
### convert_model folder
    This folder contains script to convert models created using the 'train_MLP_simple.py' into .onnx format needed for the VIM3 NPU SDK. This script is highly specific and needs to be updated if any changes to the NN structure, architecture or size were made.

### helpers folder
    'checkNewDataset.py' is used to check, that the loaded dataset was correctly created and as an overall sanity check before further debugging.

    'conv_bag_to_tens.py' is used to convert .bag files from flights into PyTorch tensors compatible with visualisation scripts.

    'loss_fns.py' contains cutsom loss functions, however they act as simple MAE/MSE loss in used training scripts, as their relative weights were disabled in training configuration scripts.

### proof_of_concept folder
    'nn_train_1.py' is older proof of concept training script, that was utilized to train the first 'position reference' only NNs

    'nn_train_new.py' is newer proof of concept training script, that was utilized to train subsequent NNs capable of tracking both position and velocity reference and which was optimized for faster training

    'utils.py' contains simple helper function to load .csv saved datasets

### trajectory folder
    This folder contains scripts used to generate waypoints for trajectory generation and scripts used for their visualisation and manipulation as well as .txt files containing all waypoints actually utilized during training and testing

    'trajec_gen_init.py' is initial waypoint generating script utilized for initial NN training.

    'trajec_gen_hor_vert.py' is later created waypoint generating script made to battle NN's struggle with vertical trajectory following and with vertical to horizontal and horizontal to vertical transitions.

## visualisation folder
    'graph_from_tensorboard.py' is used to extract data from tensorboard log files and plot them into graphs

    'heatmap_comparison.py' is used to compare flown trajectories saved as PyTorch tensors, match them onto each other, plot them in 2D and 3D, and create all other used performance metric comparison graphs

    'stats_dashboard.py' is a helper of 'heatmap_comparison.py'. It renders the statistics that go into 'stats.txt' as 'stats_dashboard.html' as well - a single self-contained page (just open it, no server needed) where you pick one metric and see every controller's value for it side by side, plus a scorecard of all metrics at once

## working_train_scripts
    This folder contain the main NN training scripts used for training. The N20 folder contains script used for training on the standard prediction horizon of N = 20, while the N60 folder contains one used on the extended prediction horizon of N = 60.

    All trained NNs can be later found inside the 'tensor_logs' file that the scripts create in both .pth and traced .pt option together with their training configs and used architecture, as well as their (de)normalization .json file.
