"""Shared deployment defaults and official checkpoint identities."""
import os
import platform
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = SOURCE_ROOT / "external-assets"
CHECKPOINTS = {
    "backbone": (
        "DinoBloom-B.pth", 528094030, "03e64e849bfb383f8400e2c95166f32c",
        "https://zenodo.org/records/10908163/files/DinoBloom-B.pth?download=1",
    ),
    "sae": (
        "final_sparse_autoencoder_dinov2_vitb14_-2_resid_49152.pt",
        302193856, "9b58dbb81fa3c8402466cbc8f0056c4b",
        "https://nefeli.helmholtz-munich.de/api/records/fdn7v-4vt65/files/"
        "final_sparse_autoencoder_dinov2_vitb14_-2_resid_49152.pt/content",
    ),
}


def add_root(parser):
    parser.add_argument("--root", type=Path,
                        default=Path(os.environ.get("HEMAAGENT_ROOT", DEFAULT_ROOT)))


def checkpoint_dir(root):
    return root / "checkpoints" / "CytoSAE"


def select_device(torch, requested):
    available = {"cpu": True, "cuda": torch.cuda.is_available(),
                 "mps": torch.backends.mps.is_available()}
    if requested == "auto":
        preferred = "mps" if platform.system() == "Darwin" else "cuda"
        selected = preferred if available[preferred] else "cpu"
        print(f"Device auto: {selected} (preferred {preferred} available: {available[preferred]})")
        return selected
    if not available[requested]:
        raise RuntimeError(f"Requested device {requested} is unavailable")
    return requested
