import torch


def load_dataset(path):
    print(f"\nLoading dataset from: {path}\n")

    # IMPORTANT: load as TorchScript archive
    module = torch.jit.load(path)

    # Extract tensors from module attributes
    data = {}

    print("Keys in dataset:")
    for name, param in module.named_parameters(recurse=False):
        data[name] = param
        print(f"  {name:15s} shape={tuple(param.shape)} dtype={param.dtype}")

    for name, buffer in module.named_buffers(recurse=False):
        data[name] = buffer
        print(f"  {name:15s} shape={tuple(buffer.shape)} dtype={buffer.dtype}")

    print()

    # Now we can safely use it as dictionary
    N = data["pred_states"].shape[0]
    L_pred = data["pred_states"].shape[1]
    L_ctrl = data["combThrust"].shape[1]

    assert L_ctrl == L_pred - 1, \
        f"Mismatch! combThrust length {L_ctrl} != L_pred - 1 ({L_pred - 1})"

    print("✔ Horizon consistency check passed.")
    print(f"Dataset size: {N} samples\n")

    indices_to_print = [0, 1, N//4, N//3, N//2, N - 1] if N > 2 else list(range(N))

    for idx in indices_to_print:
        print("=" * 60)
        print(f"SAMPLE INDEX: {idx}")
        print("=" * 60)

        print("timestamp:", data["timestamp"][idx])
        print("cur_state:", data["cur_state"][idx])
        print("acc_lin:", data["acc_lin"][idx])
        print("acc_ang:", data["acc_ang"][idx])
        print("First predicted state:", data["pred_states"][idx, 0])
        print("Last predicted state:", data["pred_states"][idx, -1])
        print("Control sequence:", data["combThrust"][idx])
        print("\n")
    return data


if __name__ == "__main__":
    # Change this to your file
    folder_path = "/home/horna/nmpc_workspace/src/fast_nmpc/packages/controller_module/data/"
    filename = "dataset_DAgger_1_4g.pt"
    file_path = folder_path+filename

    dataset = load_dataset(file_path)