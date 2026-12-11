"""Run verified CytoSAE weights on ten deterministic Acevedo images."""
import argparse
import csv
import json
import resource
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from deployment_paths import CHECKPOINTS, add_root, checkpoint_dir, select_device, SOURCE_ROOT
from download_official_weights import verify


class CheckpointConfig:
    """Store fields from the publisher's serialized training configuration."""


def load_models(args):
    torch.manual_seed(42)
    provenance = {
        **{key: {"bytes": size, "md5": md5, "sha256": verify(getattr(args, key), size, md5)}
           for key, (_, size, md5, _) in CHECKPOINTS.items()},
        "device": args.device,
        "torch": torch.__version__,
    }

    # The verified author checkpoint serializes its configuration as a Python object.
    with torch.serialization.safe_globals([
        (CheckpointConfig, "src.sae_training.config.ViTSAERunnerConfig"),
    ]):
        checkpoint = torch.load(args.sae, map_location="cpu", weights_only=True)
    config = checkpoint.get("cfg", checkpoint.get("config"))
    if not isinstance(config, dict):
        config = vars(config)
    if config.get("gated_sae") or config["block_layer"] != -2 or config["module_name"] != "resid":
        raise ValueError("Checkpoint configuration differs from the standard residual SAE")
    shapes = {"W_enc": (768, 49152), "b_enc": (49152,), "W_dec": (49152, 768), "b_dec": (768,)}
    state = checkpoint["state_dict"]
    if set(state) != set(shapes):
        raise ValueError(f"Unexpected SAE keys: {set(state) ^ set(shapes)}")
    provenance["sae_state_shapes"] = shapes
    provenance["sae_parameters"] = sum(t.numel() for t in state.values())
    for key, shape in shapes.items():
        tensor = state[key]
        if tensor.shape != shape or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid SAE tensor {key}")
    w_enc, b_enc, w_dec, b_dec = (
        state[key].to(args.device) for key in shapes
    )

    model = torch.hub.load(str(args.dino_source), "dinov2_vitb14", source="local", pretrained=False)
    teacher = torch.load(args.backbone, map_location="cpu", weights_only=True)["teacher"]
    backbone = {
        key.removeprefix("backbone."): value
        for key, value in teacher.items()
        if "dino_head" not in key and "ibot_head" not in key
    }
    model.pos_embed = torch.nn.Parameter(torch.zeros(1, 257, 768))
    model.load_state_dict(backbone, strict=True)
    model.to(args.device).eval()
    provenance["backbone_parameters"] = sum(t.numel() for t in model.parameters())
    provenance["backbone_blocks"] = len(model.blocks)

    height, width = config["image_height"], config["image_width"]
    preprocess = transforms.Compose([
        transforms.Resize((height, width)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    return model, (w_enc, b_enc, w_dec, b_dec), preprocess, (height, width), provenance


def run(args):
    model, weights, preprocess, (height, width), provenance = load_models(args)
    w_enc, b_enc, w_dec, b_dec = weights
    candidates = sorted(
        path for path in args.images.rglob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    )
    if len(candidates) < 10:
        raise ValueError("At least ten images are required")
    # Uniformly sample the sorted manifest without using labels or model outputs.
    images = [candidates[i * len(candidates) // 10] for i in range(10)]
    expected_tokens = (height // 14) * (width // 14) + 1
    activations = []
    hook = model.blocks[-2].register_forward_hook(
        lambda module, inputs, output: activations.append(output)
    )

    rows = []
    try:
        with torch.inference_mode():
            for index, path in enumerate(images, 1):
                with Image.open(path) as image:
                    batch = preprocess(image.convert("RGB")).unsqueeze(0).to(args.device)
                if args.device == "mps":
                    torch.mps.synchronize()
                start = time.perf_counter()
                activations.clear()
                model(batch)
                if len(activations) != 1 or activations[0].shape != (1, expected_tokens, 768):
                    raise ValueError("Unexpected ViT residual shape")
                patches = activations[0][0, 1:].to(w_enc.dtype)
                # Standard CytoSAE forward from sparse_autoencoder.py, without training losses.
                concepts = ((patches - b_dec) @ w_enc + b_enc).relu()
                restored = concepts @ w_dec + b_dec
                if args.device == "mps":
                    torch.mps.synchronize()
                elapsed = time.perf_counter() - start
                memory = {
                    "mps_tensor_bytes_sample": torch.mps.current_allocated_memory(),
                    "mps_driver_bytes_sample": torch.mps.driver_allocated_memory(),
                } if args.device == "mps" else {}
                if not all(torch.isfinite(t).all().item() for t in (batch, patches, concepts, restored)):
                    raise ValueError(f"Non-finite input or output on image {index}")
                peaks = concepts.amax(dim=0)
                value, concept = peaks.max(dim=0)
                if value.item() <= 0:
                    raise ValueError(f"No positive SAE activation on image {index}")
                rows.append({
                    "image_index": index,
                    "image": path.relative_to(args.images).as_posix(),
                    "forward_seconds": elapsed,
                    "nan_or_inf": False,
                    **memory,
                    "input_shape": list(batch.shape),
                    "patch_shape": list(patches.shape),
                    "latent_shape": list(concepts.shape),
                    "reconstruction_shape": list(restored.shape),
                    "patch_mse": (restored - patches).square().mean().item(),
                    "mean_active_latents_per_patch": (concepts > 0).sum(dim=-1).float().mean().item(),
                    "peak_concept": concept.item(),
                    "peak_activation": value.item(),
                })
    finally:
        hook.remove()

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "smoke_test.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    provenance["image_count"] = len(rows)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    provenance["peak_process_rss_bytes"] = rss if sys.platform == "darwin" else rss * 1024
    (args.output / "smoke_test_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_root(parser)
    for name in ("backbone", "sae", "dino-source", "images", "output"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()
    args.backbone = args.backbone or checkpoint_dir(args.root) / CHECKPOINTS["backbone"][0]
    args.sae = args.sae or checkpoint_dir(args.root) / CHECKPOINTS["sae"][0]
    args.dino_source = args.dino_source or SOURCE_ROOT / "DinoBloom"
    args.images = args.images or args.root / "datasets/Acevedo/PBC_dataset_normal_DIB"
    args.output = args.output or args.root / "results/CytoSAE"
    args.device = select_device(torch, args.device)
    run(args)
