#!/usr/bin/env python3
"""Train a slice-aware classifier.

This is the main entry point for the Slice-Aware Training workflow.
It demonstrates the full 6-step pipeline:
  1. Define slicing functions
  2. Apply them to produce a slice matrix
  3. Initialize a SliceAwareClassifier
  4. Prepare slice-aware dataloaders
  5. Train with the multi-task Trainer
  6. Evaluate per-slice performance

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dict_dataset import DictDataset, DictDataLoader
from src.evaluation.scorer import Scorer
from src.models.slice_aware_classifier import SliceAwareClassifier
from src.slicing.applier import PandasSFApplier
from src.slicing.slicing_function import SlicingFunction, slicing_function
from src.training.trainer import Trainer
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def generate_synthetic_data(
    n_train: int = 500,
    n_valid: int = 100,
    n_features: int = 16,
    seed: int = 42,
):
    """Generate synthetic binary classification data with slice structure.

    Creates data where certain feature patterns define meaningful slices
    (e.g., high-magnitude features, specific feature ranges).

    Args:
        n_train: Number of training examples.
        n_valid: Number of validation examples.
        n_features: Feature dimensionality.
        seed: Random seed.

    Returns:
        Tuple of (train_X, train_Y, valid_X, valid_Y) as numpy arrays,
        plus a pandas DataFrame for SF application.
    """
    import pandas as pd

    rng = np.random.RandomState(seed)

    def _make_split(n):
        X = rng.randn(n, n_features).astype(np.float32)
        # Label based on a linear boundary with noise
        weights = rng.randn(n_features).astype(np.float32)
        logits = X @ weights + rng.randn(n) * 0.5
        Y = (logits > 0).astype(np.int64)

        # Create a DataFrame for slicing function application
        df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(n_features)])
        df["label"] = Y
        # Add derived features for slicing
        df["magnitude"] = np.linalg.norm(X, axis=1)
        df["feat_0_positive"] = (X[:, 0] > 0).astype(int)
        return X, Y, df

    train_X, train_Y, train_df = _make_split(n_train)
    valid_X, valid_Y, valid_df = _make_split(n_valid)

    return train_X, train_Y, train_df, valid_X, valid_Y, valid_df


def define_slicing_functions():
    """Define example slicing functions for synthetic data.

    Returns:
        List of SlicingFunction objects.
    """

    @slicing_function()
    def high_magnitude(x):
        """Data points with high feature magnitude."""
        return 1 if x.magnitude > 3.0 else 0

    @slicing_function()
    def positive_feat_0(x):
        """Data points where feature 0 is positive."""
        return 1 if x.feat_0_positive == 1 else 0

    @slicing_function()
    def low_magnitude(x):
        """Data points with low feature magnitude (near decision boundary)."""
        return 1 if x.magnitude < 2.0 else 0

    return [high_magnitude, positive_feat_0, low_magnitude]


def main():
    parser = argparse.ArgumentParser(
        description="Train a slice-aware classifier",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--n-train", type=int, default=500, help="Number of training examples"
    )
    parser.add_argument(
        "--n-valid", type=int, default=100, help="Number of validation examples"
    )
    parser.add_argument(
        "--n-features", type=int, default=16, help="Feature dimensionality"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed"
    )
    args = parser.parse_args()

    # Load configuration
    config_path = Path(args.config)
    if config_path.exists():
        config = load_config(str(config_path))
    else:
        logger.warning("Config file not found at %s, using defaults", config_path)
        config = {}

    training_config = config.get("training", {})
    model_config = config.get("model", {})

    # =========================================================
    # Step 0: Generate or load data
    # =========================================================
    logger.info("Generating synthetic data...")
    train_X, train_Y, train_df, valid_X, valid_Y, valid_df = generate_synthetic_data(
        n_train=args.n_train,
        n_valid=args.n_valid,
        n_features=args.n_features,
        seed=args.seed,
    )
    logger.info(
        "Data: %d train, %d valid, %d features",
        len(train_Y), len(valid_Y), args.n_features,
    )

    # =========================================================
    # Step 1: Define slicing functions
    # =========================================================
    logger.info("Step 1: Defining slicing functions...")
    sfs = define_slicing_functions()
    slice_names = [sf.name for sf in sfs]
    logger.info("Defined %d slicing functions: %s", len(sfs), slice_names)

    # =========================================================
    # Step 2: Apply slicing functions
    # =========================================================
    logger.info("Step 2: Applying slicing functions...")
    sf_applier = PandasSFApplier(sfs)
    S_train = sf_applier.apply(train_df, progress_bar=False)
    S_valid = sf_applier.apply(valid_df, progress_bar=False)
    logger.info("Slice matrix shapes: train=%s, valid=%s", S_train.shape, S_valid.shape)

    # Report slice coverage
    for name in S_train.dtype.names:
        coverage = S_train[name].mean()
        logger.info("  Slice '%s': %.1f%% coverage", name, coverage * 100)

    # =========================================================
    # Step 3: Initialize SliceAwareClassifier
    # =========================================================
    logger.info("Step 3: Initializing SliceAwareClassifier...")
    head_dim = model_config.get("head_dim", 128)

    base_architecture = nn.Sequential(
        nn.Linear(args.n_features, head_dim),
        nn.ReLU(),
        nn.Linear(head_dim, head_dim),
        nn.ReLU(),
    )

    classifier = SliceAwareClassifier(
        base_architecture=base_architecture,
        head_dim=head_dim,
        slice_names=slice_names,
    )
    n_params = sum(p.numel() for p in classifier.parameters())
    logger.info("Model initialized with %d parameters", n_params)

    # =========================================================
    # Step 4: Prepare slice-aware dataloaders
    # =========================================================
    logger.info("Step 4: Preparing slice-aware dataloaders...")
    batch_size = training_config.get("batch_size", 32)

    train_dataset = DictDataset.from_tensors(
        X_tensor=torch.tensor(train_X),
        Y_tensor=torch.tensor(train_Y),
        split="train",
    )
    valid_dataset = DictDataset.from_tensors(
        X_tensor=torch.tensor(valid_X),
        Y_tensor=torch.tensor(valid_Y),
        split="valid",
    )

    train_dl = classifier.make_slice_dataloader(
        train_dataset, S_train, batch_size=batch_size, shuffle=True
    )
    valid_dl = classifier.make_slice_dataloader(
        valid_dataset, S_valid, batch_size=batch_size, shuffle=False
    )

    logger.info(
        "Train labels: %d keys, Valid labels: %d keys",
        len(train_dl.dataset.Y_dict),
        len(valid_dl.dataset.Y_dict),
    )

    # =========================================================
    # Step 5: Train the model
    # =========================================================
    logger.info("Step 5: Training slice-aware model...")
    trainer = Trainer(
        n_epochs=training_config.get("n_epochs", 5),
        lr=training_config.get("lr", 0.001),
        l2=training_config.get("l2", 0.0),
        grad_clip=training_config.get("grad_clip", 1.0),
        optimizer=training_config.get("optimizer", "adam"),
        lr_scheduler=training_config.get("lr_scheduler", "constant"),
        seed=training_config.get("seed", 42),
        progress_bar=training_config.get("progress_bar", True),
    )
    trainer.fit(classifier, [train_dl, valid_dl])

    # =========================================================
    # Step 6: Evaluate slice performance
    # =========================================================
    logger.info("Step 6: Evaluating per-slice performance...")
    results = classifier.score_slices([valid_dl], as_dataframe=True)
    logger.info("\nPer-slice results:\n%s", results.to_string(index=False))

    logger.info("Slice-aware training workflow complete!")


if __name__ == "__main__":
    main()
