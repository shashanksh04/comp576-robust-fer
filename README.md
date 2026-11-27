# Robust Facial Expression Classification

COMP 576, Rice University. Team: Shashank, Ethan Sim, Sai Teja Manchala.

This repository contains source code, tests, and dependency requirements for comparing A (small CNN from scratch), B (ImageNet MobileNetV2), and C (the same pretrained model with brightness, blur, and random-erasing augmentation). The three core source files match the frozen experiment code. Dataset images, notebooks, checkpoints, manifests, and experiment outputs are excluded from this public repository.

## Setup

Use a Python environment with PyTorch and the dependencies in requirements.txt. A GPU is recommended; the training code selects CUDA, Apple MPS, or CPU as available. Obtain the FER2013 folder distribution separately, preserving its terms, with train and test folders each containing angry, disgust, fear, happy, neutral, sad, and surprise subfolders.

```bash
pip install -r requirements.txt
python -m unittest test_data test_engine
python run.py prepare --data "/path/to/FER Dataset" --output prepared_v1 --seed 42 --val-fraction 0.15
python run.py freeze-protocol --output protocol_v1.json
```

Preparation checks exact decoded-grayscale duplicates, conflicting labels, and source train/test overlap. It freezes a class-stratified validation split. It does not establish identity independence or remove all near duplicates. For a faithful reproduction of the reported study, use the original frozen manifest and protocol from the team's retained experiment archive rather than changing the source dataset.

## Training

Use the same options for all models, changing only --model. Start with A, then run B and C:

```bash
python run.py train --data "/path/to/FER Dataset" --manifest prepared_v1/manifest.csv --output runs_v1 --model A --seed 42 --size 96 --batch-size 64 --epochs 20 --head-epochs 3 --patience 5 --class-weights
```

B/C train only the classifier head for 3 epochs, then fine-tune the final 4 feature blocks. Adam uses 0.001 for the head/full phase and 0.0001 for fine-tuning. Checkpoints are selected by clean validation macro-F1. Add --resume to continue an interrupted run with the same settings. Use a separate output directory for smoke tests with --limit; do not use smoke-test checkpoints for final comparisons.

## Evaluation

```bash
python run.py evaluate --data "/path/to/FER Dataset" --manifest prepared_v1/manifest.csv --run runs_v1/B_seed42 --protocol protocol_v1.json --split val
```

Repeat for A and C. Fix all settings and selected checkpoints before final test evaluation. For a fixed, predeclared evaluation, replace --split val with --split test --final-test. Evaluate all three models with identical protocol settings. The study's original test results have already been examined; do not tune on them and describe them as unseen.

The protocol includes brightness multipliers 0.75/0.50/0.30, blur radii 0.6/1.2/1.8 source-image pixels, and deterministic square occlusion with target area fractions 0.10/0.20/0.30. There are three location replicates at each occlusion severity. Average those replicates within severity before equally averaging the nine degradation-family/severity scores. Clean macro-F1 is reported separately. Evaluation also saves accuracy, per-class recall, confusion matrices, parameter counts, and network-only batch-one latency.

Only one training seed was used in the course study. Synthetic corruptions do not establish real-world or demographic generalization. Dataset expression labels should not be interpreted as measurements of internal emotional states. Exact reruns can vary with library and GPU versions.

## References

FER2013: https://arxiv.org/abs/1307.0414
MobileNetV2: https://arxiv.org/abs/1801.04381
Random Erasing: https://arxiv.org/abs/1708.04896
