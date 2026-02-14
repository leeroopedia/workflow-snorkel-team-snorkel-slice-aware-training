"""MultitaskClassifier: base multi-task neural network model.

Executes task-specific operation sequences over a shared module pool,
supporting multiple loss functions, output functions, and evaluation
scorers per task.
"""

import logging
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch import Tensor

from src.data.dict_dataset import DictDataLoader, XDict, YDict
from src.models.task import Operation, Task

logger = logging.getLogger(__name__)

RESERVED_INPUT = "_input_"


class MultitaskClassifier(nn.Module):
    """A multi-task classifier that shares modules across tasks.

    Builds a combined module pool from all tasks and executes each task's
    operation sequence independently, sharing weights where module names
    overlap.

    Args:
        tasks: List of Task objects defining the multi-task model.
        name: Optional classifier name.
        device: Device index (-1 for CPU, >=0 for GPU).
    """

    def __init__(
        self,
        tasks: List[Task],
        name: Optional[str] = None,
        device: int = -1,
    ) -> None:
        super().__init__()
        self.name = name or "MultitaskClassifier"
        self.device = torch.device(
            f"cuda:{device}" if device >= 0 and torch.cuda.is_available() else "cpu"
        )

        self.module_pool = nn.ModuleDict()
        self.task_names: Set[str] = set()
        self.op_sequences: Dict[str, List[Operation]] = {}
        self.loss_funcs: Dict[str, Any] = {}
        self.output_funcs: Dict[str, Any] = {}
        self.scorers: Dict[str, Any] = {}

        self._build_network(tasks)
        self.to(self.device)

    def _build_network(self, tasks: List[Task]) -> None:
        """Aggregate modules and configurations from all tasks."""
        for task in tasks:
            self.add_task(task)

    def add_task(self, task: Task) -> None:
        """Add a task to the classifier.

        Args:
            task: Task to add. Modules with the same name are shared.
        """
        if task.name in self.task_names:
            raise ValueError(f"Task '{task.name}' already exists")

        self.task_names.add(task.name)
        self.op_sequences[task.name] = task.op_sequence
        self.loss_funcs[task.name] = task.loss_func
        self.output_funcs[task.name] = task.output_func
        self.scorers[task.name] = task.scorer

        for module_name, module in task.module_pool.items():
            if module_name in self.module_pool:
                logger.debug(
                    "Module '%s' shared across tasks", module_name
                )
            else:
                self.module_pool[module_name] = module

    def forward(
        self,
        X_dict: XDict,
        task_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Execute forward pass for specified tasks.

        Args:
            X_dict: Input feature dictionary.
            task_names: Tasks to execute (defaults to all tasks).

        Returns:
            Dictionary mapping operation names to their outputs.
        """
        if task_names is None:
            task_names = list(self.task_names)

        output_dict: Dict[str, Any] = {RESERVED_INPUT: X_dict}

        for task_name in task_names:
            for op in self.op_sequences[task_name]:
                if op.name in output_dict:
                    continue

                # Resolve inputs
                inputs = []
                for inp in op.inputs:
                    if isinstance(inp, tuple):
                        op_name, field_key = inp
                        if op_name == RESERVED_INPUT:
                            inputs.append(X_dict[field_key])
                        else:
                            val = output_dict[op_name]
                            if isinstance(val, dict):
                                inputs.append(val[field_key])
                            else:
                                inputs.append(val)
                    else:
                        if inp in output_dict:
                            inputs.append(output_dict[inp])
                        elif inp in X_dict:
                            inputs.append(X_dict[inp])
                        else:
                            raise ValueError(
                                f"Input '{inp}' not found for operation '{op.name}'"
                            )

                module = self.module_pool[op.module_name]
                output_dict[op.name] = module(*inputs)

        return output_dict

    def calculate_loss(
        self,
        X_dict: XDict,
        Y_dict: YDict,
    ) -> Tuple[Dict[str, Tensor], Dict[str, int]]:
        """Compute per-task losses, filtering inactive labels (== -1).

        Args:
            X_dict: Input feature dictionary.
            Y_dict: Label dictionary mapping task names to label tensors.

        Returns:
            Tuple of (loss_dict, count_dict) where loss_dict maps task names
            to loss tensors and count_dict maps to active sample counts.
        """
        output_dict = self.forward(X_dict)
        loss_dict: Dict[str, Tensor] = {}
        count_dict: Dict[str, int] = {}

        for task_name in self.task_names:
            if task_name not in Y_dict:
                continue

            labels = Y_dict[task_name]
            # Find the last operation for this task (the head)
            head_name = self.op_sequences[task_name][-1].name
            logits = output_dict[head_name]

            # Filter inactive samples (label == -1)
            active_mask = labels != -1
            active_count = active_mask.sum().item()

            if active_count > 0:
                active_logits = logits[active_mask]
                active_labels = labels[active_mask]
                loss = self.loss_funcs[task_name](active_logits, active_labels)
                loss_dict[task_name] = loss
                count_dict[task_name] = active_count

        return loss_dict, count_dict

    def _calculate_probs(
        self,
        X_dict: XDict,
        task_names: Optional[List[str]] = None,
    ) -> Dict[str, Tensor]:
        """Compute output probabilities per task.

        Args:
            X_dict: Input feature dictionary.
            task_names: Tasks to compute for (defaults to all).

        Returns:
            Dictionary mapping task names to probability tensors.
        """
        if task_names is None:
            task_names = list(self.task_names)

        output_dict = self.forward(X_dict, task_names)
        probs_dict: Dict[str, Tensor] = {}

        for task_name in task_names:
            head_name = self.op_sequences[task_name][-1].name
            logits = output_dict[head_name]
            probs_dict[task_name] = self.output_funcs[task_name](logits)

        return probs_dict

    @torch.no_grad()
    def predict(
        self,
        dataloader: DictDataLoader,
        return_preds: bool = False,
        remap_labels: Optional[Dict[str, Optional[str]]] = None,
    ) -> Dict[str, Dict[str, Tensor]]:
        """Generate predictions on a dataloader.

        Args:
            dataloader: DictDataLoader to predict on.
            return_preds: If True, include hard predictions.
            remap_labels: Dict mapping label names to task names for evaluation.

        Returns:
            Dict mapping task names to dicts with 'golds', 'probs',
            and optionally 'preds' tensors.
        """
        self.eval()
        remap_labels = remap_labels or {}
        labels_to_tasks = self._get_labels_to_tasks(
            list(dataloader.dataset.Y_dict.keys()), remap_labels
        )

        results: Dict[str, Dict[str, List[Tensor]]] = {}
        for label_name, task_name in labels_to_tasks.items():
            results[label_name] = {"golds": [], "probs": []}
            if return_preds:
                results[label_name]["preds"] = []

        for X_dict, Y_dict in dataloader:
            X_dict = self._move_to_device(X_dict)
            Y_dict = self._move_to_device(Y_dict)

            probs_dict = self._calculate_probs(
                X_dict, list(set(labels_to_tasks.values()))
            )

            for label_name, task_name in labels_to_tasks.items():
                if label_name in Y_dict:
                    results[label_name]["golds"].append(Y_dict[label_name])
                probs = probs_dict[task_name]
                results[label_name]["probs"].append(probs)
                if return_preds:
                    preds = probs.argmax(dim=1)
                    results[label_name]["preds"].append(preds)

        # Concatenate results
        final: Dict[str, Dict[str, Tensor]] = {}
        for label_name in results:
            final[label_name] = {}
            for key, tensors in results[label_name].items():
                if tensors:
                    final[label_name][key] = torch.cat(tensors, dim=0)

        return final

    @torch.no_grad()
    def score(
        self,
        dataloaders: List[DictDataLoader],
        remap_labels: Optional[Dict[str, Optional[str]]] = None,
        as_dataframe: bool = False,
    ) -> Union[Dict[str, float], pd.DataFrame]:
        """Score the model on one or more dataloaders.

        Args:
            dataloaders: List of DictDataLoaders to evaluate.
            remap_labels: Dict mapping label names to task names.
            as_dataframe: If True, return results as a DataFrame.

        Returns:
            Dict mapping "{label}/{dataset}/{split}/{metric}" to scores,
            or a DataFrame with columns [label, dataset, split, metric, score].
        """
        self.eval()
        remap_labels = remap_labels or {}
        all_metrics: Dict[str, float] = {}

        for dataloader in dataloaders:
            predictions = self.predict(
                dataloader, return_preds=True, remap_labels=remap_labels
            )
            dataset_name = dataloader.dataset.name
            split = dataloader.dataset.split

            labels_to_tasks = self._get_labels_to_tasks(
                list(dataloader.dataset.Y_dict.keys()), remap_labels
            )

            for label_name, task_name in labels_to_tasks.items():
                if label_name not in predictions:
                    continue
                pred_data = predictions[label_name]
                if "golds" not in pred_data or "probs" not in pred_data:
                    continue

                golds = pred_data["golds"].cpu().numpy()
                probs = pred_data["probs"].cpu().numpy()
                preds = pred_data.get("preds", probs.argmax(axis=1))
                if isinstance(preds, Tensor):
                    preds = preds.cpu().numpy()

                # Filter out inactive labels
                active = golds != -1
                if active.sum() == 0:
                    continue

                scorer = self.scorers.get(task_name)
                if scorer is None:
                    continue

                scores = scorer.score(
                    golds=golds[active],
                    preds=preds[active],
                    probs=probs[active],
                )

                for metric_name, score_val in scores.items():
                    key = f"{label_name}/{dataset_name}/{split}/{metric_name}"
                    all_metrics[key] = score_val

        if as_dataframe:
            rows = []
            for key, val in all_metrics.items():
                parts = key.split("/")
                rows.append({
                    "label": parts[0],
                    "dataset": parts[1],
                    "split": parts[2],
                    "metric": parts[3],
                    "score": val,
                })
            return pd.DataFrame(rows)

        return all_metrics

    def _get_labels_to_tasks(
        self,
        label_names: List[str],
        remap_labels: Dict[str, Optional[str]],
    ) -> Dict[str, str]:
        """Map label names to task names, applying remapping.

        Args:
            label_names: Available label names in the dataset.
            remap_labels: User-specified remappings.

        Returns:
            Dict mapping label names to their corresponding task names.
        """
        mapping: Dict[str, str] = {}
        for label_name in label_names:
            if label_name in remap_labels:
                task_name = remap_labels[label_name]
                if task_name is not None:
                    mapping[label_name] = task_name
            elif label_name in self.task_names:
                mapping[label_name] = label_name

        return mapping

    def _move_to_device(self, d: Dict[str, Any]) -> Dict[str, Any]:
        """Move tensor values in a dict to the model's device."""
        return {
            k: v.to(self.device) if isinstance(v, Tensor) else v
            for k, v in d.items()
        }

    def save(self, model_path: str) -> None:
        """Save model state dict to disk.

        Args:
            model_path: Path to save the model.
        """
        torch.save(self.state_dict(), model_path)
        logger.info("Model saved to %s", model_path)

    def load(self, model_path: str) -> None:
        """Load model state dict from disk.

        Args:
            model_path: Path to load the model from.
        """
        self.load_state_dict(torch.load(model_path, map_location=self.device))
        logger.info("Model loaded from %s", model_path)
