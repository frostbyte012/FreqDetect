# AdvGuard

**A lightweight, model-agnostic detector for adversarial attacks on machine learning models.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-green.svg)](https://www.python.org/)
[![Build Status](https://img.shields.io/badge/build-passing-brightgreen.svg)](#)

AdvGuard inspects inputs to a deployed model and flags those that show signs of adversarial perturbation — such as FGSM, PGD, Carlini-Wagner, and patch attacks — before they reach your model in production. It works as a drop-in wrapper around any PyTorch, TensorFlow, or ONNX classifier.

---

## Features

- **Model-agnostic** — wraps any image, text, or tabular classifier with no retraining required.
- **Multiple detection strategies** — statistical, feature-squeezing, and learned detectors that can be combined into an ensemble.
- **Low latency** — adds a few milliseconds per input, suitable for online inference.
- **Configurable thresholds** — tune the trade-off between false positives and missed attacks.
- **Detailed reports** — every flagged input comes with a confidence score and the detector(s) that triggered.

---

## Supported Attacks

| Attack | Type | Detection Strategy |
|--------|------|--------------------|
| FGSM | Gradient-based | Feature squeezing, statistical |
| PGD | Iterative gradient | Feature squeezing, learned |
| Carlini-Wagner (C&W) | Optimization-based | Learned detector |
| DeepFool | Decision-boundary | Statistical |
| Adversarial patches | Localized | Saliency anomaly |
| Black-box / query-based | Transfer | Input distribution monitoring |

---

## Installation

```bash
pip install advguard
```

Or from source:

```bash
git clone https://github.com/your-org/advguard.git
cd advguard
pip install -e .
```

**Requirements:** Python 3.9+, NumPy, and one of PyTorch ≥ 2.0, TensorFlow ≥ 2.12, or ONNX Runtime.

---

## Quick Start

```python
import torch
from advguard import Detector

# Your trained model
model = torch.load("resnet50.pt").eval()

# Wrap it with a detector
detector = Detector(
    model=model,
    strategies=["feature_squeezing", "statistical"],
    threshold=0.85,
)

# Inspect a single input
result = detector.inspect(image_tensor)

if result.is_adversarial:
    print(f"Attack detected! confidence={result.confidence:.2f}")
    print(f"Triggered by: {result.triggered_strategies}")
else:
    prediction = model(image_tensor)
```

---

## Usage

### Batch inspection

```python
results = detector.inspect_batch(images)        # list of InspectionResult
flagged = [r for r in results if r.is_adversarial]
print(f"{len(flagged)} / {len(results)} inputs flagged")
```

### Ensemble of detectors

```python
detector = Detector(
    model=model,
    strategies=["feature_squeezing", "statistical", "learned"],
    ensemble="majority_vote",   # or "any", "weighted"
    threshold=0.9,
)
```

### Guarded inference

Reject suspicious inputs automatically and fall back to a safe default:

```python
@detector.guard(on_attack="reject")
def predict(x):
    return model(x)

label = predict(image_tensor)   # raises AdversarialInputError if flagged
```

---

## Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `strategies` | `["statistical"]` | Detection methods to apply. |
| `threshold` | `0.85` | Score above which an input is flagged. |
| `ensemble` | `"any"` | How to combine multiple strategies. |
| `device` | `"auto"` | `"cpu"`, `"cuda"`, or `"auto"`. |
| `calibration_data` | `None` | Clean samples used to fit statistical baselines. |

Calibrating on a sample of clean data reduces false positives:

```python
detector.calibrate(clean_loader)
```

---

## How It Works

AdvGuard does not modify your model. Instead, each strategy looks for the fingerprints adversarial examples tend to leave behind:

1. **Feature squeezing** compares the model's output on the original input against a reduced-precision version (bit-depth reduction, spatial smoothing). Large disagreement suggests a fragile, adversarial input.
2. **Statistical detection** measures how far an input's internal activations fall from the distribution of clean training data.
3. **Learned detection** uses a small auxiliary classifier trained to separate clean from perturbed inputs.

Scores from each strategy are normalized to `[0, 1]` and combined according to the configured ensemble rule.

---

## Benchmarks

Detection rate on CIFAR-10 with a ResNet-50 target (ε = 8/255), at a 5% false-positive rate:

| Attack | Detection Rate |
|--------|----------------|
| FGSM | 96.2% |
| PGD-20 | 93.7% |
| C&W | 88.1% |
| DeepFool | 90.4% |

*Numbers are illustrative; reproduce with `python benchmarks/run.py`.*

---

## Roadmap

- [ ] Support for NLP transformer models
- [ ] Real-time monitoring dashboard
- [ ] Adaptive-attack stress-testing suite
- [ ] ONNX export of learned detectors

---

## Contributing

Contributions are welcome. Please open an issue to discuss substantial changes before submitting a pull request, and run `pytest` and `ruff check .` before pushing.

---

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.

---

## Citation

If you use AdvGuard in academic work, please cite:

```bibtex
@software{advguard2026,
  title  = {AdvGuard: A Model-Agnostic Adversarial Attack Detector},
  author = {Your Name},
  year   = {2026},
  url    = {https://github.com/your-org/advguard}
}
```
