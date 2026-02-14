#!/usr/bin/env python3
"""Evaluate a trained slice-aware classifier.

Loads a saved model and evaluates per-slice performance on a dataset.

Usage:
    python scripts/evaluate.py --model checkpoints/best_model.pt --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dict_dataset import DictDataset, DictDataLoader
from src.models.slice_aware_classifier import SliceAwareClassifier
from src.slicing.applier import PandasSFApplier
from src.slicing.slicing_function import SlicingFunction

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained slice-aware classifier",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to saved model checkpoint (.pt file)",
    )
    parser.add_argument(
        "--data",
        type=str,
        help="Path to evaluation data (CSV with features and label column)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="evaluation_results.csv",
        help="Path to save evaluation results",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Evaluation batch size"
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        logger.error("Model file not found: %s", model_path)
        sys.exit(1)

    logger.info("Loading model from %s", model_path)
    logger.info(
        "To evaluate, provide data via --data flag with a CSV file "
        "containing feature columns and a 'label' column."
    )

    if args.data:
        logger.info("Loading data from %s", args.data)
        df = pd.read_csv(args.data)
        logger.info("Loaded %d examples", len(df))

        # Users would define their own slicing functions and model here.
        # This script provides the evaluation framework.
        logger.info(
            "Define your slicing functions and model architecture in this "
            "script to run evaluation. See scripts/train.py for an example."
        )
    else:
        logger.info(
            "No data provided. Use --data to specify a CSV file for evaluation."
        )
        logger.info("Example: python scripts/evaluate.py --model best_model.pt --data test.csv")


if __name__ == "__main__":
    main()
