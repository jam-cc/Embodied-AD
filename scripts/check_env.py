"""Check the runtime and installed checkpoint files."""
import argparse
from pathlib import Path
import sys

CATEGORIES = ("bag0", "bottle3", "bowl5")


def run_check(name, check, remedy):
    try:
        detail = check()
    except Exception as exc:
        print(f"FAIL {name}: {exc}. {remedy}")
        return False
    print(f"PASS {name}: {detail}")
    return True


def check_python():
    if sys.version_info < (3, 10):
        raise RuntimeError("Python 3.10 or newer is required")
    return sys.version.split()[0]


def check_torch(device):
    import torch

    target = torch.device(device)
    torch.ones(1, device=target).cpu()
    return f"torch {torch.__version__}, {target}, CUDA build {torch.version.cuda}"


def check_gsplat(device):
    import gsplat

    if device == "cpu":
        return f"{gsplat.__version__} import; CUDA compilation is not needed for cached references"
    import torch

    def tensor(values):
        return torch.tensor(values, dtype=torch.float32, device=device)

    gsplat.rasterization(
        tensor([[0, 0, 2]]), tensor([[1, 0, 0, 0]]), tensor([[0.1, 0.1, 0.1]]),
        tensor([0.9]), tensor([[1, 0, 0]]), torch.eye(4, device=device)[None],
        tensor([[[20, 0, 8], [0, 20, 8], [0, 0, 1]]]), 16, 16, packed=False,
    )
    torch.cuda.synchronize(device)
    return f"{gsplat.__version__}; CUDA rasterization passed"


def check_models(root, categories):
    required = [root / "weights/dinov2_vitb14_reg4_pretrain.pth", root / "models/availability.json"]
    for category in categories:
        base = root / "models" / category
        required.extend([base / "detector.pt", base / "provenance.json"])
        for i in range(4):
            directory = base / "templates" / f"template{i}"
            required.extend([directory / "gs.pt", directory / "initialization.json"])
    missing = [str(path.relative_to(root)) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(", ".join(missing))
    return f"{len(required)} files for {', '.join(categories)}"


def check_vulkan():
    import sapien

    import torch

    devices = []
    for index in range(torch.cuda.device_count()):
        try:
            device = sapien.Device(f"cuda:{index}")
        except RuntimeError:
            continue
        if device.can_render():
            devices.append(index)
    if not devices:
        raise RuntimeError("No CUDA device with SAPIEN rendering support")
    return f"CUDA devices {devices}; run online/check.py for a render test"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu or CUDA device, such as cuda:0")
    parser.add_argument("--categories", choices=CATEGORIES, nargs="+", default=CATEGORIES)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--online", action="store_true", help="Check SAPIEN/Vulkan device discovery")
    args = parser.parse_args()

    checks = [
        ("Python", check_python, "Install Python 3.10."),
        ("PyTorch", lambda: check_torch(args.device), "Install the PyTorch build for your device."),
        ("gsplat", lambda: check_gsplat(args.device), "Install gsplat and, for CUDA, a compatible toolkit, compiler and Ninja."),
        ("Model files", lambda: check_models(args.root, args.categories), "Extract the backbone and category archives into the checkout."),
    ]
    if args.online:
        checks.append(("SAPIEN/Vulkan", check_vulkan, "Check SAPIEN installation and the GPU Vulkan driver."))
    return 0 if all([run_check(*check) for check in checks]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
