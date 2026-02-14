"""Training loop for MultitaskClassifier and SliceAwareClassifier.

Handles multi-task training with configurable optimizer, learning rate
scheduler, gradient clipping, checkpointing, and logging.
"""

import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.optim import SGD, Adam, Adamax
from tqdm import tqdm

from src.data.dict_dataset import DictDataLoader
from src.models.multitask_classifier import MultitaskClassifier

logger = logging.getLogger(__name__)

OPTIMIZER_REGISTRY = {
    "sgd": SGD,
    "adam": Adam,
    "adamax": Adamax,
}


class Trainer:
    """Training orchestrator for multi-task classifiers.

    Handles the training loop including loss computation, backpropagation,
    optimizer stepping, gradient clipping, evaluation, and checkpointing.

    Args:
        name: Trainer name for logging.
        n_epochs: Number of training epochs.
        lr: Learning rate.
        l2: L2 regularization weight.
        grad_clip: Maximum gradient norm for clipping.
        optimizer: Optimizer name ("sgd", "adam", or "adamax").
        lr_scheduler: LR schedule ("constant", "linear", "exponential", "step").
        seed: Random seed for reproducibility.
        progress_bar: Whether to show progress bars.
        checkpointing: Whether to save model checkpoints.
        checkpoint_dir: Directory for checkpoints.
        logging_enabled: Whether to log training metrics.
        log_dir: Directory for logs.
    """

    def __init__(
        self,
        name: Optional[str] = None,
        n_epochs: int = 5,
        lr: float = 0.001,
        l2: float = 0.0,
        grad_clip: float = 1.0,
        optimizer: str = "adam",
        lr_scheduler: str = "constant",
        seed: int = 42,
        progress_bar: bool = True,
        checkpointing: bool = False,
        checkpoint_dir: str = "checkpoints/",
        logging_enabled: bool = False,
        log_dir: str = "logs/",
    ) -> None:
        self.name = name or "Trainer"
        self.n_epochs = n_epochs
        self.lr = lr
        self.l2 = l2
        self.grad_clip = grad_clip
        self.optimizer_name = optimizer
        self.lr_scheduler_name = lr_scheduler
        self.seed = seed
        self.progress_bar = progress_bar
        self.checkpointing = checkpointing
        self.checkpoint_dir = checkpoint_dir
        self.logging_enabled = logging_enabled
        self.log_dir = log_dir

        self._optimizer = None
        self._lr_scheduler = None

    def fit(
        self,
        model: MultitaskClassifier,
        dataloaders: List[DictDataLoader],
    ) -> None:
        """Train the model on the provided dataloaders.

        Args:
            model: MultitaskClassifier (or SliceAwareClassifier) to train.
            dataloaders: List of DictDataLoaders. The trainer identifies
                train/valid/test splits by the dataset.split attribute.
        """
        self._set_seed()

        # Separate dataloaders by split
        train_loaders = [dl for dl in dataloaders if dl.dataset.split == "train"]
        valid_loaders = [dl for dl in dataloaders if dl.dataset.split == "valid"]

        if not train_loaders:
            raise ValueError("No training dataloaders found (split='train')")

        # Setup optimizer
        self._optimizer = self._create_optimizer(model)
        self._lr_scheduler = self._create_lr_scheduler()

        if self.checkpointing:
            os.makedirs(self.checkpoint_dir, exist_ok=True)

        best_score = -float("inf")
        logger.info("Starting training for %d epochs", self.n_epochs)

        for epoch in range(1, self.n_epochs + 1):
            model.train()
            epoch_losses: Dict[str, float] = {}
            epoch_counts: Dict[str, int] = {}

            # Create batches from all training dataloaders
            all_batches = []
            for dl in train_loaders:
                for batch in dl:
                    all_batches.append(batch)

            # Shuffle batches across tasks
            random.shuffle(all_batches)

            iterator = tqdm(
                all_batches,
                desc=f"Epoch {epoch}/{self.n_epochs}",
                disable=not self.progress_bar,
            )

            for X_dict, Y_dict in iterator:
                # Move to device
                X_dict = model._move_to_device(X_dict)
                Y_dict = model._move_to_device(Y_dict)

                self._optimizer.zero_grad()
                loss_dict, count_dict = model.calculate_loss(X_dict, Y_dict)

                if not loss_dict:
                    continue

                # Sum losses across tasks
                total_loss = sum(loss_dict.values())
                total_loss.backward()

                # Gradient clipping
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), self.grad_clip
                    )

                self._optimizer.step()

                # Track losses
                for task_name, loss in loss_dict.items():
                    epoch_losses[task_name] = epoch_losses.get(task_name, 0.0) + loss.item()
                    epoch_counts[task_name] = epoch_counts.get(task_name, 0) + count_dict[task_name]

                # Update progress bar
                avg_loss = total_loss.item() / max(len(loss_dict), 1)
                iterator.set_postfix(loss=f"{avg_loss:.4f}")

            # Step LR scheduler
            if self._lr_scheduler is not None:
                self._lr_scheduler.step()

            # Log epoch summary
            loss_summary = {
                task: total / max(epoch_counts.get(task, 1), 1)
                for task, total in epoch_losses.items()
            }
            logger.info(
                "Epoch %d/%d - Losses: %s",
                epoch,
                self.n_epochs,
                {k: f"{v:.4f}" for k, v in loss_summary.items()},
            )

            # Validation
            if valid_loaders:
                metrics = model.score(valid_loaders)
                logger.info("Epoch %d - Validation: %s", epoch, metrics)

                # Checkpointing (save best)
                if self.checkpointing:
                    # Use average of all metrics as checkpoint criterion
                    avg_score = np.mean(list(metrics.values())) if metrics else 0
                    if avg_score > best_score:
                        best_score = avg_score
                        path = os.path.join(self.checkpoint_dir, "best_model.pt")
                        model.save(path)
                        logger.info("Saved best model (score=%.4f)", best_score)

        logger.info("Training complete")

    def _create_optimizer(self, model: MultitaskClassifier) -> torch.optim.Optimizer:
        """Create the optimizer based on configuration.

        Args:
            model: Model whose parameters to optimize.

        Returns:
            PyTorch optimizer instance.
        """
        if self.optimizer_name not in OPTIMIZER_REGISTRY:
            raise ValueError(
                f"Unknown optimizer '{self.optimizer_name}'. "
                f"Available: {list(OPTIMIZER_REGISTRY.keys())}"
            )
        cls = OPTIMIZER_REGISTRY[self.optimizer_name]
        return cls(model.parameters(), lr=self.lr, weight_decay=self.l2)

    def _create_lr_scheduler(self) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
        """Create a learning rate scheduler.

        Returns:
            LR scheduler instance, or None for constant schedule.
        """
        if self.lr_scheduler_name == "constant":
            return None
        elif self.lr_scheduler_name == "linear":
            return torch.optim.lr_scheduler.LinearLR(
                self._optimizer, start_factor=1.0, end_factor=0.1,
                total_iters=self.n_epochs,
            )
        elif self.lr_scheduler_name == "exponential":
            return torch.optim.lr_scheduler.ExponentialLR(
                self._optimizer, gamma=0.95
            )
        elif self.lr_scheduler_name == "step":
            return torch.optim.lr_scheduler.StepLR(
                self._optimizer, step_size=max(self.n_epochs // 3, 1), gamma=0.1
            )
        else:
            logger.warning(
                "Unknown lr_scheduler '%s', using constant",
                self.lr_scheduler_name,
            )
            return None

    def _set_seed(self) -> None:
        """Set random seeds for reproducibility."""
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
