import torch
import numpy as np
import sys

print("Python OK:", sys.version)
print("NumPy OK:", np.__version__)
print("PyTorch OK:", torch.__version__)
print("CUDA dostupné:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("CUDA verze:", torch.version.cuda)
    print("Počet GPU zařízení:", torch.cuda.device_count())
    print("Jméno GPU:", torch.cuda.get_device_name(0))
