"""Retrieve a class-contrast latent and visualize author-style patch attribution."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from deployment_paths import CHECKPOINTS, SOURCE_ROOT, add_root, checkpoint_dir, select_device
from smoke_test import load_models


def run(args):
    manifest = json.loads((args.chunks / "manifest.json").read_text())
    entries = manifest["entries"]
    labels = np.array([row[-1] for row in entries])
    classes = np.unique(labels)
    starts = list(range(0, len(entries), manifest["chunk"]))
    totals = np.zeros((len(classes), 49152))
    for start in starts:
        with np.load(args.chunks / f"chunk_{start:06}.npz") as chunk:
            counts = chunk["counts"]
        for index, label in enumerate(classes):
            totals[index] += counts[labels[start:start + len(counts)] == label].sum(0)
    sizes = np.array([(labels == name).sum() for name in classes])
    means = totals / sizes[:, None]
    other = (totals.sum(0) - totals) / (len(entries) - sizes[:, None])
    # Require nonzero, repeatable support within the selected class.
    contrast = np.where(means >= 1, means - other, -np.inf)
    target, latent = np.unravel_index(contrast.argmax(), contrast.shape)
    scores, errors = [], []
    for start in starts:
        with np.load(args.chunks / f"chunk_{start:06}.npz") as chunk:
            scores.extend(chunk["counts"][:, latent])
            errors.extend(chunk["mse"])
    scores, errors = np.array(scores), np.array(errors)
    same_class = np.flatnonzero(labels == classes[target])
    top = same_class[np.argsort(-scores[same_class].astype(int), kind="stable")[:3]]
    missed = same_class[scores[same_class] == 0]
    low = missed[np.argmax(errors[missed])] if len(missed) else same_class[np.argmin(scores[same_class])]
    highest_error = int(errors.argmax())
    chosen = [*map(int, top), int(low), highest_error]
    tags = ["High count 1", "High count 2", "High count 3", "Low count in target class", "Highest reconstruction MSE"]
    args.output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.boxplot([scores[labels == label] for label in classes], tick_labels=classes, showfliers=False)
    ax.tick_params(axis="x", rotation=35)
    ax.set(ylabel="Patches with activation > 0.2", title=f"Acevedo class distributions | latent {latent}")
    fig.savefig(args.output / "acevedo_latent_distribution.png", dpi=170)
    plt.close(fig)

    model, (we, be, _, bd), preprocess, (height, width), _ = load_models(args)
    residual = []
    handle = model.blocks[-2].register_forward_hook(lambda m, x, y: residual.append(y))
    fig, axes = plt.subplots(len(chosen), 3, figsize=(8, 2.25 * len(chosen)), layout="constrained")
    cases = []
    try:
        with torch.inference_mode():
            for axes_row, index, tag in zip(axes, chosen, tags):
                _, relative, label = entries[index]
                with Image.open(args.images / relative) as src:
                    image = src.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
                    model(preprocess(src.convert("RGB")).unsqueeze(0).to(args.device))
                patches = residual.pop()[0, 1:]
                activation = ((patches - bd) @ we[:, latent] + be[latent]).relu()
                grid = activation.cpu().numpy().reshape(16, 16)
                weight = grid / max(float(grid.max()), 1e-12)
                pixel_weight = np.repeat(np.repeat(weight, 14, axis=0), 14, axis=1)
                y, x = np.unravel_index(grid.argmax(), grid.shape)
                axes_row[0].imshow(image)
                if grid.max() > 0:
                    axes_row[0].add_patch(plt.Rectangle((x * 14, y * 14), 14, 14,
                                                         fill=False, edgecolor="yellow", lw=1.5))
                axes_row[1].imshow(grid, cmap="magma", interpolation="nearest")
                axes_row[2].imshow(np.asarray(image) / 255 * pixel_weight[:, :, None])
                for ax in axes_row:
                    ax.axis("off")
                axes_row[0].set_title(f"{tag}\n{label}", fontsize=9)
                axes_row[1].set_title(f"Peak {grid.max():.2f} | count {scores[index]}", fontsize=9)
                axes_row[2].set_title("Activation-weighted image", fontsize=9)
                cases.append(dict(row=index, label=str(label), sample=relative, selection=tag,
                                  peak=float(grid.max()), patch_y=int(y), patch_x=int(x),
                                  count=int(scores[index]), mse=float(errors[index])))
    finally:
        handle.remove()
    fig.suptitle(f"Latent {latent} | exploratory patch attribution")
    fig.savefig(args.output / "acevedo_latent_attribution.png", dpi=170)
    plt.close(fig)
    result = dict(latent=int(latent), selected_class=str(classes[target]),
                  selection="Maximum class-minus-other mean patch count across all classes and latents",
                  class_mean_counts=dict(zip(map(str, classes), map(float, means[:, latent]))), cases=cases)
    (args.output / "acevedo_latent_cases.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_root(parser)
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dino-source", type=Path, default=SOURCE_ROOT / "DinoBloom")
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    args = parser.parse_args()
    args.device = select_device(torch, args.device)
    args.images = args.root / "datasets/Acevedo/PBC_dataset_normal_DIB"
    args.backbone = checkpoint_dir(args.root) / CHECKPOINTS["backbone"][0]
    args.sae = checkpoint_dir(args.root) / CHECKPOINTS["sae"][0]
    run(args)
