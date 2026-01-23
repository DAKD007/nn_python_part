import torch
import csv
from dataclasses import dataclass
import time

# Sizes
DRONESTATE_SIZE = 13
VECTOR3_SIZE = 3
VECTOR4_SIZE = 4
FIXED_TRAJ_LEN = 21

filename = "/home/horna/nmpc_workspace/src/fast_nmpc/packages/controller_module/data/dataset_1_3.5g.csv"

@dataclass
class DroneStateStruct:
    pos: torch.Tensor       # (3,)
    quat: torch.Tensor      # (4,)
    vel: torch.Tensor       # (3,)
    omega: torch.Tensor     # (3,)

    @staticmethod
    def from_tensor(tensor: torch.Tensor):
        return DroneStateStruct(
            pos=tensor[0:3],
            quat=tensor[3:7],
            vel=tensor[7:10],
            omega=tensor[10:13]
        )

def parse_drone_state(values):
    return torch.tensor([float(v) for v in values], dtype=torch.float32)

'''def load_csv(filename):
    timestamps = []
    refTypes = []
    states = []
    ref_trajs = []
    out_states = []
    thrusts = []

    with open(filename, newline='') as csvfile:
        reader = csv.reader(csvfile)
        next(reader)  # skip header

        for row in reader:
            row = [v for v in row if v]

            timestamp = float(row[0])
            refType = bool(int(row[1]))
            lenOfTraj = int(row[2])

            idx = 3
            state = parse_drone_state(row[idx: idx + DRONESTATE_SIZE])
            idx += DRONESTATE_SIZE

            ref_traj = []
            for _ in range(lenOfTraj):
                ref_traj.append(parse_drone_state(row[idx: idx + DRONESTATE_SIZE]))
                idx += DRONESTATE_SIZE
            ref_traj = torch.stack(ref_traj)  # shape: (lenOfTraj, DRONESTATE_SIZE)

            out_state = parse_drone_state(row[idx: idx + VECTOR3_SIZE])
            idx += VECTOR3_SIZE

            thrust = parse_drone_state(row[idx: idx + VECTOR4_SIZE])

            timestamps.append(timestamp)
            refTypes.append(refType)
            states.append(state)
            ref_trajs.append(ref_traj)
            out_states.append(out_state)
            thrusts.append(thrust)

    # Convert lists to tensors where possible
    timestamps = torch.tensor(timestamps, dtype=torch.float32)
    refTypes = torch.tensor(refTypes, dtype=torch.bool)
    states = torch.stack(states)
    out_states = torch.stack(out_states)
    thrusts = torch.stack(thrusts)

    return timestamps, refTypes, states, ref_trajs, out_states, thrusts'''
def load_csv(filename):
    timestamps = []
    states = []
    ref_trajs = []
    out_states = []
    thrusts = []

    with open(filename, newline='') as csvfile:
        reader = csv.reader(csvfile)
        next(reader)  # skip header

        for row in reader:
            row = [v for v in row if v]

            timestamp = float(row[0])
            refType = bool(int(row[1]))
            lenOfTraj = int(row[2])

            if not refType:
                continue

            idx = 3
            state = parse_drone_state(row[idx: idx + DRONESTATE_SIZE])
            idx += DRONESTATE_SIZE

            curr_traj = []
            for _ in range(lenOfTraj):
                ds = parse_drone_state(row[idx: idx + DRONESTATE_SIZE])
                curr_traj.append(ds)
                idx += DRONESTATE_SIZE

            traj = torch.stack(curr_traj)
            if lenOfTraj > FIXED_TRAJ_LEN:
                traj = traj[:FIXED_TRAJ_LEN]
            elif lenOfTraj < FIXED_TRAJ_LEN:
                last = traj[-1].unsqueeze(0)
                repeat_n = FIXED_TRAJ_LEN - lenOfTraj
                traj = torch.cat([traj, last.repeat(repeat_n, 1)], dim=0)

            out_state = parse_drone_state(row[idx: idx + VECTOR3_SIZE])
            idx += VECTOR3_SIZE
            thrust = parse_drone_state(row[idx: idx + VECTOR4_SIZE])

            timestamps.append(timestamp)
            states.append(state)
            ref_trajs.append(traj)
            out_states.append(out_state)
            thrusts.append(thrust)

    timestamps = torch.tensor(timestamps, dtype=torch.float32)
    states = torch.stack(states)
    ref_trajs = torch.stack(ref_trajs)
    out_states = torch.stack(out_states)
    thrusts = torch.stack(thrusts)

    return timestamps, states, ref_trajs, out_states, thrusts

#for time debug
start_time = time.time()

# Load the data
timestamps, states, ref_trajs, out_states, thrusts = load_csv(filename)

end_time = time.time()
print("Time to load the dataset: ", end_time-start_time)

# Print first 5 records as structs
for i in range(min(5, len(states))):
    print(f"Record {i+1}:")
    print(f"  timestamp: {timestamps[i].item()}")
    #print(f"  trajRef: {refTypes[i].item()}")
    
    state_struct = DroneStateStruct.from_tensor(states[i])
    print(f"  state:")
    print(f"    pos: {state_struct.pos}")
    print(f"    quat: {state_struct.quat}")
    print(f"    vel: {state_struct.vel}")
    print(f"    omega: {state_struct.omega}")
    
    print(f"  ref_traj shape: {ref_trajs[i].shape}")  # variable length
    #print(f"First state in trajectory: {ref_trajs[i][0]}")
    
    out_state_struct = DroneStateStruct(pos=out_states[i], quat=None, vel=None, omega=None)
    print(f"  out_state: {out_states[i]}")
    
    print(f"  thrust: {thrusts[i]}")
    print()
print("Complete end of python script: ", time.time()-start_time)

