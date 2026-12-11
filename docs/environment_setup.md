# Environment and execution

Create a Python 3.11 virtual environment. The archived run used PyTorch 2.8.0 and torchvision 0.23.0 on Apple MPS. On Linux use the corresponding PyTorch CPU or CUDA build. Install numpy, scipy, scikit-learn, matplotlib, pandas, Pillow and the external DinoBloom dependencies. The full historical environment was not locked.

Set CYTOSAE_ASSETS to a directory with the verified `checkpoints/CytoSAE/` pair and `datasets/Acevedo/` inputs, including the local-protocol `dataset_manifest.csv`. That manifest has path and class information and must be prepared locally. Review the reader in the extraction script. Set DINOBLOOM_SOURCE to a separate author checkout with its DINOv2 dependency. Choose mps on Mac, cuda on compatible Linux or cpu. Set CYTOSAE_OFFICIAL to an authorized pinned CytoSAE checkout for the optional AML probe. The checkpoint identities and links are in [deployment_paths.py](../scripts/deployment_paths.py).

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 numpy scipy scikit-learn matplotlib pandas Pillow
python scripts/acevedo_extract.py --root "$CYTOSAE_ASSETS" --dino-source "$DINOBLOOM_SOURCE" --device "${DEVICE:-cpu}" --output runs/acevedo
python scripts/evaluate_cytosae.py --acevedo runs/acevedo --output runs/acevedo
python scripts/evaluate_cytosae.py --official-source "$CYTOSAE_OFFICIAL" --output runs/aml
```

Acevedo extraction requires the verified weights and compatible manifest. The AML probe requires the original author-provided barcode assets and does not substitute other data. See [third-party terms](../THIRD_PARTY_NOTICES.md).
