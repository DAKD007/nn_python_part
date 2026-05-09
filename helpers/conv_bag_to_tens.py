import os
import rosbag
import torch
import torch.nn as nn

# ==============================================================================
# PYTORCH MODULE FOR EXPORT
# ==============================================================================
class TelemetryDataModule(nn.Module):
    """
    A dummy module used solely to save tensors as buffers so they can be 
    loaded via torch.jit.load and accessed via named_buffers().
    """
    def __init__(self, data_dict):
        super().__init__()
        for key, tensor in data_dict.items():
            # Registering as a buffer ensures it is saved with the model state
            # without requiring gradients
            self.register_buffer(key, tensor)

# ==============================================================================
# EXTRACTION HELPER
# ==============================================================================
def extract_drone_state(state_msg):
    """
    Converts a DroneStateMsg into a 13-element list matching the IDX structure.
    """
    # Extracts the POS, ATT, VEL, and OME from DroneStateMsg 
    return [
        # POS 
        state_msg.pose.position.x, state_msg.pose.position.y, state_msg.pose.position.z,
        # ATT - This might be wrong, an 'wxyz' might have been used, check later during usage
        state_msg.pose.orientation.x, state_msg.pose.orientation.y, state_msg.pose.orientation.z, state_msg.pose.orientation.w,
        # VEL 
        state_msg.twist.linear.x, state_msg.twist.linear.y, state_msg.twist.linear.z,
        # OME 
        state_msg.twist.angular.x, state_msg.twist.angular.y, state_msg.twist.angular.z
    ]

# ==============================================================================
# MAIN CONVERSION LOGIC
# ==============================================================================
def convert_rosbag_to_dataset(bag_path, topic_name, output_path):
    bag_path = os.path.expanduser(bag_path)
    
    if not os.path.exists(bag_path):
        print(f"Error: Bag file '{bag_path}' not found!")
        return

    print(f"Reading {bag_path}...")
    bag = rosbag.Bag(bag_path)

    # Initialize lists to hold sequential data
    cur_states, ref_states = [], []
    low_t, high_t, high_r = [], [], []
    comput_times, b_rates_out, thrusts_out = [], [], []

    for topic, msg, t in bag.read_messages(topics=[topic_name]):
        # 1. Current State
        cur_states.append(extract_drone_state(msg.initial_state))

        # 2. Reference State
        if len(msg.reference_trajectory) > 0:
            ref_states.append(extract_drone_state(msg.reference_trajectory[0]))
        else:
            ref_states.append([0.0] * 13) # Fallback if empty

        # 3. Computation Time
        comput_times.append(msg.computation_time_us)

        # 4. Control Outputs (Thrust & Body Rates)
        if len(msg.control_outputs) > 0 and len(msg.predicted_drone_states) > 0:
            # Extract the 4 motor thrusts from the first step in the horizon
            motor_thrusts = msg.control_outputs[0].commanded_thrusts
            
            # Sum them to get the total collective thrust
            collective_thrust = sum(motor_thrusts)
            thrusts_out.append(collective_thrust)
            
            # Body rates are from the first DroneState in predicted_drone_states
            first_pred_state = msg.predicted_drone_states[0]
            b_rates_out.append([
                first_pred_state.twist.angular.x, 
                first_pred_state.twist.angular.y, 
                first_pred_state.twist.angular.z
            ])
        else:
            thrusts_out.append(0.0)
            b_rates_out.append([0.0, 0.0, 0.0])

        # 5. Violation Flags
        # Safely check if the new fields exist (for backward compatibility with old bags)
        # Assuming that if one of the flags exist they all do...
        if hasattr(msg, 'low_thrust_flag'):
            low_t.append(int(msg.low_thrust_flag))
            high_t.append(int(msg.high_thrust_flag))
            high_r.append(int(msg.high_rates_flag))
        else:
            # Fallback for older rosbags that don't have these fields
            low_t.append(0)
            high_t.append(0)
            high_r.append(0)

    bag.close()

    # ==============================================================================
    # DATA VERIFICATION CHECK
    # ==============================================================================
    if len(cur_states) > 0:
        first_pos = cur_states[0][0:3]
        last_pos = cur_states[-1][0:3]
        
        print(f"\n--- Data Verification ---")
        print(f"Total messages parsed: {len(cur_states)}")
        print(f"First logged position (x, y, z): {first_pos[0]:.4f}, {first_pos[1]:.4f}, {first_pos[2]:.4f}")
        print(f"Last logged position (x, y, z):  {last_pos[0]:.4f}, {last_pos[1]:.4f}, {last_pos[2]:.4f}")
        print(f"-------------------------\n")
    else:
        print("\n[!] Warning: No messages were found in the specified topic. The dataset will be empty.\n")

    # ==============================================================================
    # CONVERT TO TENSORS (Matching C++ dtypes exactly)
    # ==============================================================================
    data_dict = {
        "cur_state": torch.tensor(cur_states, dtype=torch.float64),
        "ref_state": torch.tensor(ref_states, dtype=torch.float64),
        "low_thrust_flag": torch.tensor(low_t, dtype=torch.uint8),
        "high_thrust_flag": torch.tensor(high_t, dtype=torch.uint8),
        "body_rates_flag": torch.tensor(high_r, dtype=torch.uint8),
        "comput_time": torch.tensor(comput_times, dtype=torch.float64),
        "b_rates_out": torch.tensor(b_rates_out, dtype=torch.float64),
        "thrust_out": torch.tensor(thrusts_out, dtype=torch.float64),
    }

    # Instantiate dummy module with the data
    module = TelemetryDataModule(data_dict)

    # Script the module so it can be saved and loaded by torch.jit
    scripted_module = torch.jit.script(module)
    scripted_module.save(output_path)
    
    print(f"Success! Saved dataset to {output_path}")

# Usage:
convert_rosbag_to_dataset(
    "~/bag_files/real_flights_rtk_2_soft/30_2026_04_02_19_47_19_inn_soft_3g/_2026-04-02-19-48-02.bag", # Bag to load
    "/uav59/control_manager/controller_module/Telemetry", #uav1 for simulation uav59 for real flights
    "compRealFlight_2_soft_simpRealFlight_3g.pt" # Saved file name
)