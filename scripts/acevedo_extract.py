"""Stream verified CytoSAE inference into resumable, image-level Acevedo chunks."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from deployment_paths import CHECKPOINTS, SOURCE_ROOT, add_root, checkpoint_dir, select_device
from smoke_test import load_models


def manifest(path, images):
    grouped = defaultdict(list)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            label = row["label"]
            parts = Path(row["image_path"]).parts
            image = images.joinpath(*parts[parts.index(images.name) + 1:])
            with image.open("rb") as payload:
                digest = hashlib.file_digest(payload, "sha256").hexdigest()
            grouped[digest].append((str(image.relative_to(images)), label))
    # Drop every image of conflicting groups, then retain one identical copy per consistent group.
    clean = [(digest, *sorted(rows)[0]) for digest, rows in grouped.items()
             if len({label for _, label in rows}) == 1]
    return sorted(clean), {"manifest_rows": sum(map(len, grouped.values())),
                            "conflict_rows": sum(len(rows) for rows in grouped.values()
                                                 if len({y for _, y in rows}) > 1)}


def run(args):
    torch.set_num_threads(4)
    entries, audit = manifest(args.manifest, args.images)
    args.output.mkdir(parents=True, exist_ok=True)
    fingerprints = {"entries": entries, "audit": audit, "chunk": args.chunk,
                    "batch": args.batch, "device": args.device,
                    "experiment": "acevedo-patch-count-02-v1"}
    metadata = args.output / "manifest.json"
    encoded = json.dumps(fingerprints, sort_keys=True)
    if metadata.exists() and metadata.read_text() != encoded:
        raise ValueError("Existing extraction manifest or settings differ")
    metadata.write_text(encoded)
    print(f"Deduplicated {len(entries)} images from {audit}", flush=True)
    if shutil.disk_usage(args.output).free < 2**33:
        raise OSError("Extraction requires at least 8 GiB free")
    model, (we, be, wd, bd), preprocess, size, provenance = load_models(args)
    if size != (224, 224):
        raise ValueError(f"Unexpected official input size: {size}")
    (args.output / "weights.json").write_text(json.dumps(provenance, indent=2))
    residual = []
    handle = model.blocks[-2].register_forward_hook(lambda m, x, y: residual.append(y))
    try:
        with torch.inference_mode():
            for start in range(0, len(entries), args.chunk):
                target = args.output / f"chunk_{start:06}.npz"
                if target.exists():
                    continue
                begin = time.perf_counter()
                stop = min(start + args.chunk, len(entries))
                values = defaultdict(list)
                for offset in range(start, stop, args.batch):
                    batch = []
                    for _, rel, _ in entries[offset:min(offset + args.batch, stop)]:
                        with Image.open(args.images / rel) as im:
                            batch.append(preprocess(im.convert("RGB")))
                    model(torch.stack(batch).to(args.device))
                    tokens = residual.pop()
                    if tokens.shape != (len(batch), 257, 768):
                        raise ValueError(f"Unexpected residual shape {tokens.shape}")
                    patches = tokens[:, 1:]
                    z = ((patches - bd) @ we + be).relu()
                    reconstructed = z @ wd + bd
                    mse = (reconstructed - patches).square().mean((1, 2))
                    peaks, ids = z.flatten(1).max(1)
                    if not torch.isfinite(mse).all().item() or not torch.isfinite(peaks).all().item():
                        raise ValueError(f"Non-finite reconstruction or activation at {offset}")
                    tensors = {
                        "raw": patches.mean(1), "reconstructed": reconstructed.mean(1),
                        "counts": (z > 0.2).sum(1, dtype=torch.int32),
                        "mse": mse, "l0": (z > 0).sum(2, dtype=torch.int32).float().mean(1),
                        "peaks": peaks, "peak_latent": ids % z.shape[-1],
                        "peak_patch": ids // z.shape[-1],
                    }
                    for key, tensor in tensors.items():
                        array = tensor.cpu().numpy()
                        values[key].append(array.astype(np.uint16) if key == "counts" else array)
                total = time.perf_counter() - begin
                usage = torch.mps.driver_allocated_memory() if args.device == "mps" else 0
                staging = target.with_suffix(".tmp")
                with staging.open("wb") as stream:
                    np.savez_compressed(stream, **{k: np.concatenate(v) for k, v in values.items()},
                                        seconds=total, driver_bytes=usage)
                os.replace(staging, target)
                print(f"{stop}/{len(entries)} | {total:.1f}s | driver {usage / 2**30:.2f} GiB | "
                      f"chunk {target.stat().st_size / 2**20:.2f} MiB", flush=True)
    finally:
        handle.remove()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_root(parser)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dino-source", type=Path, default=SOURCE_ROOT / "DinoBloom")
    parser.add_argument("--batch", type=int, default=4, choices=(1, 2, 4, 8))
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    args = parser.parse_args()
    if args.chunk <= 0:
        parser.error("--chunk must be positive")
    args.device = select_device(torch, args.device)
    args.images = args.root / "datasets/Acevedo/PBC_dataset_normal_DIB"
    args.manifest = args.root / "datasets/Acevedo/dataset_manifest.csv"
    args.backbone = checkpoint_dir(args.root) / CHECKPOINTS["backbone"][0]
    args.sae = checkpoint_dir(args.root) / CHECKPOINTS["sae"][0]
    run(args)
