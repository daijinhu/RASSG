# RASSG

Code and data for **Repair-Aware Semantic Survival Gating for Streaming Tool Execution**.

## Installation

Python 3.11–3.13 is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[model,dev]'
```

For cached evaluation only, install with `python -m pip install -e .`.

## Data

`data/recast/` contains synthetic audio, manifests, annotated traces, arrival streams, and cached model predictions used by the evaluation code. `checkpoints/` contains the trained models. Audio paths are relative to this directory.

Public datasets: [Audio2Tool](https://huggingface.co/datasets/RVtech/Audio2Tool) and [Full-Duplex-Bench](https://github.com/DanielLin94144/Full-Duplex-Bench).

Data files are tracked with Git LFS. After cloning:

```bash
git lfs install
git lfs pull
python scripts/verify_data.py
```

## Usage

```bash
# Evaluate
python scripts/evaluate.py --output outputs/evaluation

# Predict
python scripts/predict.py --seed 0 --output outputs/predictions_seed0.npz

# Train the neural predictor
python scripts/train.py --seed 0 --output outputs/model_seed0.pt

# Run tests
python -m pytest
```

Configuration is in `configs/`. Source code is in `src/dualclock/`.
