# Snorkel Slice-Aware Training

> Train classifiers that maintain robust performance across critical data subsets using per-slice heads and attention-based combination.

## Overview

### What is this?

Slice-Aware Training is a technique for building models that perform well not just on average, but on every important subset of your data. It works by identifying critical data "slices" with simple functions, then training a model with specialized heads for each slice that are combined via learned attention.

### Why use this?

Standard models often achieve good aggregate metrics while silently failing on important subpopulations. A spam classifier might have 95% accuracy overall but miss 40% of short-text spam. Slice-Aware Training directly addresses this by giving the model explicit awareness of the subsets you care about, ensuring no critical slice is left behind.

### When to use this?

Use this workflow when:
- Your model needs reliable performance on specific, identifiable data subsets
- Aggregate metrics mask poor performance on important subpopulations
- You can write simple rules that identify the subsets you care about
- You're working on binary classification tasks

**Example use cases:**
- Ensuring a content classifier handles short texts, rare languages, and edge cases equally well
- Training a medical model that performs reliably across different patient demographics
- Building a fraud detector that catches both high-value and micro-transaction fraud patterns

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 1.10+
- No GPU required (CPU training supported)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-snorkel-team-snorkel-slice-aware-training.git
cd workflow-snorkel-team-snorkel-slice-aware-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full workflow with synthetic data
python scripts/train.py --config config/default.yaml

# Customize data size and features
python scripts/train.py --n-train 1000 --n-valid 200 --n-features 32
```

---

## Project Structure

```
workflow-snorkel-team-snorkel-slice-aware-training/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Training hyperparameters and settings
├── src/
│   ├── slicing/                   # Step 1-2: Slice definition and application
│   │   ├── slicing_function.py    # SlicingFunction class and decorator
│   │   └── applier.py             # PandasSFApplier for slice matrix generation
│   ├── data/                      # Step 4: Data loading
│   │   └── dict_dataset.py        # DictDataset and DictDataLoader
│   ├── models/                    # Step 3: Model architecture
│   │   ├── task.py                # Task and Operation abstractions
│   │   ├── multitask_classifier.py # Base multi-task model
│   │   ├── slice_aware_classifier.py # SliceAwareClassifier with slice heads
│   │   └── slice_combiner.py      # Attention-based slice combination
│   ├── training/                  # Step 5: Training loop
│   │   └── trainer.py             # Multi-task Trainer with scheduling
│   ├── evaluation/                # Step 6: Evaluation
│   │   └── scorer.py              # Multi-metric Scorer
│   └── utils/
│       └── config.py              # YAML config loading
├── scripts/
│   ├── train.py                   # Main entry point: full 6-step workflow
│   └── evaluate.py                # Evaluation entry point
└── tests/
    ├── test_slicing.py            # Tests for slicing functions
    ├── test_data.py               # Tests for dataset/dataloader
    └── test_scorer.py             # Tests for evaluation scorer
```

**Why this structure?** The directory layout mirrors the 6-step workflow: `slicing/` handles steps 1-2 (define and apply slicing functions), `models/` handles step 3 (classifier initialization), `data/` handles step 4 (dataloader preparation), `training/` handles step 5, and `evaluation/` handles step 6. This makes it easy to find the code for any workflow step.

---

## Configuration

All training parameters are controlled via `config/default.yaml`. You can also override them with command-line arguments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `training.n_epochs` | Number of training epochs | `5` |
| `training.lr` | Learning rate | `0.001` |
| `training.optimizer` | Optimizer type (sgd, adam, adamax) | `adam` |
| `training.batch_size` | Training batch size | `32` |
| `training.grad_clip` | Max gradient norm | `1.0` |
| `model.head_dim` | Output dim of base architecture | `128` |
| `slice_combiner.temperature` | Softmax temperature for attention | `1.0` |

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: Define Slicing Functions

Slicing functions identify critical data subsets. Each takes a data point and returns `1` (in slice) or `0` (not in slice):

```python
from src.slicing import slicing_function

@slicing_function()
def short_text(x):
    """Identify short text examples."""
    return 1 if len(x.text) < 20 else 0

@slicing_function(name="rare_category")
def rare_cat(x):
    """Identify rare category examples."""
    return 1 if x.category in ["niche_A", "niche_B"] else 0
```

#### Step 2: Apply Slicing Functions

Apply SFs across your dataset to produce a slice membership matrix:

```python
from src.slicing import PandasSFApplier

applier = PandasSFApplier([short_text, rare_cat])
S_train = applier.apply(train_df)
# S_train is a numpy recarray: S_train["short_text"] gives binary membership
```

#### Step 3: Initialize the SliceAwareClassifier

Provide a base neural network and slice names:

```python
from src.models import SliceAwareClassifier
import torch.nn as nn

base_arch = nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU())
classifier = SliceAwareClassifier(
    base_architecture=base_arch,
    head_dim=128,
    slice_names=["short_text", "rare_category"],
)
```

#### Step 4: Prepare Slice-Aware DataLoaders

Convert datasets into slice-aware dataloaders:

```python
from src.data import DictDataset

dataset = DictDataset.from_tensors(X_tensor, Y_tensor, split="train")
train_dl = classifier.make_slice_dataloader(dataset, S_train, batch_size=32)
```

#### Step 5: Train

```python
from src.training import Trainer

trainer = Trainer(n_epochs=10, lr=0.001, optimizer="adam")
trainer.fit(classifier, [train_dl, valid_dl])
```

#### Step 6: Evaluate Per-Slice Performance

```python
results = classifier.score_slices([test_dl], as_dataframe=True)
print(results)
# Shows accuracy and F1 for each slice independently
```

### Advanced Options

- **Custom metrics**: Pass custom functions to `Scorer(custom_metric_funcs={"my_metric": fn})`
- **LR scheduling**: Set `lr_scheduler="step"` or `"exponential"` in config
- **Checkpointing**: Enable via `checkpointing: true` in config to save the best model

---

## Development

### Running Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run individual test files
python tests/test_slicing.py
python tests/test_data.py
python tests/test_scorer.py
```

---

## References

- [Snorkel repository](https://github.com/snorkel-team/snorkel) - Original implementation
- [Slice-based Learning (Arxiv 1909.06349)](https://arxiv.org/abs/1909.06349) - Research paper on slice-aware models
- [Snorkel documentation](https://snorkel.readthedocs.io) - Official docs

---

## License

Apache 2.0 - See the [Snorkel repository](https://github.com/snorkel-team/snorkel) for the original license.
