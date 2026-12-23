"""Run on the team's allocated NPU before starting the server. Prints JSON locally."""
import argparse
import json
from importlib import metadata


def optional(obj, name, *args):
    fn = getattr(obj, name, None)
    if fn is None:
        return None
    try:
        return fn(*args)
    except (RuntimeError, NotImplementedError, TypeError, ValueError):
        return None


def snapshot(npu, device):
    if not 0 <= device < npu.device_count():
        raise ValueError("Select a visible logical NPU assigned to this job")
    npu.set_device(device)
    props = npu.get_device_properties(device)
    free, total = npu.mem_get_info()
    packages = {}
    for package in ("torch", "torch-npu", "vllm", "vllm-ascend", "vllm-gr"):
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = None
    return {
        "device": npu.get_device_name(device),
        "cube_cores": getattr(props, "cube_core_num", None),
        "vector_cores": getattr(props, "vector_core_num", None),
        "free_bytes_before_model": free,
        "total_bytes_visible": total,
        "bf16_supported": optional(npu, "is_bf16_supported"),
        "cann": optional(npu, "get_cann_version"),
        "driver": optional(npu, "get_cann_version", "DRIVER"),
        "packages": packages,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="logical index within the job")
    args = parser.parse_args()
    try:
        import torch
        import torch_npu  # registers torch.npu
        info = snapshot(torch.npu, args.device)
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as error:
        parser.exit(1, f"NPU inspection unavailable: {error}\n")
    print(json.dumps(info, indent=2))
