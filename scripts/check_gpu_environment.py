"""Check the local execution environment without installing dependencies."""
import argparse
import importlib
import platform
import shutil
import sys

from deployment_paths import CHECKPOINTS, add_root, checkpoint_dir, select_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_root(parser)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()
    root = args.root.resolve()
    print(f"{platform.platform()} | Python {platform.python_version()} ({sys.executable})")
    print(f"Environment: {sys.prefix}")
    ready = sys.version_info >= (3, 11) and root.is_dir()
    for path in (root, checkpoint_dir(root), root / "datasets"):
        print(f"{'OK' if path.is_dir() else 'MISSING'} {path}")
    if root.is_dir():
        free = shutil.disk_usage(root).free
        print(f"Free space under project root: {free / 1073741824:.2f} GiB")
        print(f"Combined official checkpoint size: {sum(spec[1] for spec in CHECKPOINTS.values())} bytes")
    for name in ("torch", "torchvision", "PIL", "numpy"):
        try:
            module = importlib.import_module(name)
            print(f"{name}: {getattr(module, '__version__', 'import OK')}")
            if name == "torch":
                available = module.cuda.is_available()
                print(f"CUDA available: {available}; PyTorch CUDA build: {module.version.cuda}")
                print(f"MPS built: {module.backends.mps.is_built()}, available: {module.backends.mps.is_available()}")
                device = select_device(module, args.device)
                x = module.eye(2, device=device)
                if not module.equal((x @ x).cpu(), module.eye(2)):
                    raise RuntimeError(f"Matrix probe failed on {device}")
                print(f"Matrix probe passed on {device}")
                for index in range(module.cuda.device_count()):
                    gpu = module.cuda.get_device_properties(index)
                    print(f"GPU {index}: {gpu.name}, {gpu.total_memory / 1073741824:.2f} GiB")
        except Exception as exc:
            print(f"{name}: FAILED ({exc})")
            ready = False
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
