import numpy as np
import torch
import pandas as pd
from dataclasses import dataclass

DEFAULT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

folder_path = "/home/horna/catkin_ws/src/my_controller/data/"
dataset = "dataset.csv"
whole_path = folder_path+dataset

@dataclass
class UAVData:
    timestamp: torch.Tensor
    velocity_commands: torch.Tensor
    reference: torch.Tensor
    uav_state: torch.Tensor
    acc_output: torch.Tensor
    
    def to(self, device: torch.device) -> 'UAVData':
        """Move all tensors to specified device (CPU/GPU)."""
        return UAVData(
            timestamp=self.timestamp.to(device),
            velocity_commands=self.velocity_commands.to(device),
            reference=self.reference.to(device),
            uav_state=self.uav_state.to(device),
            acc_output=self.acc_output.to(device)
        )

def load_data(file_path:str, device: torch.device = DEFAULT_DEVICE) -> UAVData:
    """
    OLD! Used for proof of concept data loading!
    Load dataset into torch tensors. If device is specified use it (Else use default - GPU if available).
    
    Expected data:
    Timestamp (double), velocityCommand (bool), reference (6x1 vector), uav_state (6x1 vector), acc_output (3x1 vector)

    Output:
    A UAVData class instance.
    """
    # load CSV
    df = pd.read_csv(file_path, skiprows=1)  # Skip the first line (header line)
    
    # Convert to tensors
    timestamps = torch.tensor(df.iloc[:, 0].values, dtype=torch.float32)
    velocity_commands = torch.tensor(df.iloc[:, 1].values, dtype=torch.float32)
    references = torch.tensor(df.iloc[:, 2:8].values, dtype=torch.float32)
    uav_states = torch.tensor(df.iloc[:, 8:14].values, dtype=torch.float32)
    acc_outputs = torch.tensor(df.iloc[:, 14:17].values, dtype=torch.float32)
    
    data = UAVData(
        timestamp=timestamps,
        velocity_commands=velocity_commands,
        reference=references,
        uav_state=uav_states,
        acc_output=acc_outputs
    )
    data = data.to(device)
    return data


def vector_dif(first:torch.Tensor, second:torch.Tensor, device: torch.device = DEFAULT_DEVICE) -> torch.Tensor:
    '''Takes two torch tensors (e.g. vectors) and return their difference -- first-second. 
       If device is specified use it (Else use default - GPU if available).'''
    first = first.to(device)
    second = second.to(device)
    return first - second
