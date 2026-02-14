"""SliceAwareClassifier: trains with per-slice heads for robust performance.

Extends MultitaskClassifier by automatically constructing per-slice
indicator and predictor heads, plus a master head that uses attention
to combine slice-specific representations.
"""

import logging
from functools import partial
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.data.dict_dataset import DictDataLoader, DictDataset
from src.evaluation.scorer import Scorer
from src.models.multitask_classifier import MultitaskClassifier
from src.models.slice_combiner import SliceCombinerModule
from src.models.task import Operation, Task

logger = logging.getLogger(__name__)


def _add_base_slice(S: np.recarray) -> np.recarray:
    """Add a 'base' slice column of all 1s if not already present.

    Args:
        S: Slice matrix (recarray).

    Returns:
        Updated recarray with 'base' column.
    """
    if "base" in S.dtype.names:
        return S

    n = len(S)
    base_col = np.ones(n, dtype=np.int64)

    # Build new recarray with base column
    new_dtype = np.dtype(S.dtype.descr + [("base", np.int64)])
    new_S = np.recarray(n, dtype=new_dtype)
    for name in S.dtype.names:
        new_S[name] = S[name]
    new_S["base"] = base_col
    return new_S


def add_slice_labels(
    dataloader: DictDataLoader,
    base_task: Task,
    S: np.recarray,
) -> None:
    """Augment a dataloader's dataset with per-slice labels.

    For each slice, creates:
    - Indicator labels: binary membership (1 = in slice, 0 = not).
    - Predictor labels: base task labels masked to -1 for out-of-slice examples.

    Args:
        dataloader: DictDataLoader whose dataset.Y_dict will be modified.
        base_task: The base classification task.
        S: Slice matrix (recarray) from PandasSFApplier.
    """
    S = _add_base_slice(S)
    dataset = dataloader.dataset
    base_labels = dataset.Y_dict[base_task.name]

    for slice_name in S.dtype.names:
        membership = torch.tensor(S[slice_name], dtype=torch.long)

        # Indicator labels: 0/1 for slice membership
        ind_key = f"{base_task.name}_slice:{slice_name}_ind"
        dataset.Y_dict[ind_key] = membership

        # Predictor labels: base labels masked by slice membership
        pred_key = f"{base_task.name}_slice:{slice_name}_pred"
        pred_labels = base_labels.clone()
        pred_labels[membership == 0] = -1  # Mask out-of-slice
        dataset.Y_dict[pred_key] = pred_labels


def convert_to_slice_tasks(
    base_task: Task,
    slice_names: List[str],
) -> List[Task]:
    """Build indicator, predictor, and master tasks for slice-aware training.

    For each slice (plus a 'base' slice), creates:
    - An indicator task: binary classification of slice membership.
    - A predictor task: the main classification on in-slice examples only.

    Then creates a master task that combines all slice representations
    via the SliceCombinerModule.

    Args:
        base_task: The original classification task.
        slice_names: Names of data slices (from slicing functions).

    Returns:
        List of all slice tasks plus the master task.
    """
    all_slice_names = list(slice_names) + ["base"]
    tasks: List[Task] = []

    # Extract the shared base architecture from the base task's module pool
    # We expect the base task to have a feature extractor module
    shared_modules = base_task.module_pool

    for slice_name in all_slice_names:
        task_prefix = f"{base_task.name}_slice:{slice_name}"

        # --- Indicator task ---
        ind_head_name = f"{task_prefix}_ind_head"
        # Determine head input dim from the base architecture
        # The indicator head predicts binary: in-slice or not
        # We create a small linear head on top of the shared features
        ind_module_pool = nn.ModuleDict(dict(shared_modules))

        # Get head_dim from any Linear layer in the module pool that looks like a head
        head_dim = None
        for mod_name, mod in shared_modules.items():
            if isinstance(mod, nn.Linear):
                head_dim = mod.in_features
                break
        if head_dim is None:
            # Fallback: use output features of last module
            for mod in shared_modules.values():
                if hasattr(mod, "out_features"):
                    head_dim = mod.out_features
                elif hasattr(mod, "output_size"):
                    head_dim = mod.output_size
            if head_dim is None:
                head_dim = 128  # Default fallback

        ind_module_pool[ind_head_name] = nn.Linear(head_dim, 2)

        # Build op sequence: reuse the base feature extractor, then indicator head
        base_ops = base_task.op_sequence[:-1]  # All ops except the final head
        ind_op = Operation(
            module_name=ind_head_name,
            inputs=[base_ops[-1].name] if base_ops else [("_input_", "input_data")],
            name=ind_head_name,
        )

        ind_task = Task(
            name=f"{task_prefix}_ind",
            module_pool=ind_module_pool,
            op_sequence=list(base_ops) + [ind_op],
            scorer=Scorer(metrics=["f1"]),
            loss_func=F.cross_entropy,
            output_func=partial(F.softmax, dim=1),
        )
        tasks.append(ind_task)

        # --- Predictor task ---
        pred_transform_name = f"{task_prefix}_pred_transform"
        pred_head_name = f"{task_prefix}_pred_head"

        pred_module_pool = nn.ModuleDict(dict(shared_modules))
        pred_module_pool[pred_transform_name] = nn.Linear(head_dim, head_dim)
        pred_module_pool[pred_head_name] = nn.Linear(head_dim, 2)

        pred_transform_op = Operation(
            module_name=pred_transform_name,
            inputs=[base_ops[-1].name] if base_ops else [("_input_", "input_data")],
            name=pred_transform_name,
        )
        pred_head_op = Operation(
            module_name=pred_head_name,
            inputs=[pred_transform_name],
            name=pred_head_name,
        )

        pred_task = Task(
            name=f"{task_prefix}_pred",
            module_pool=pred_module_pool,
            op_sequence=list(base_ops) + [pred_transform_op, pred_head_op],
            scorer=Scorer(metrics=["accuracy", "f1"]),
            loss_func=F.cross_entropy,
            output_func=partial(F.softmax, dim=1),
        )
        tasks.append(pred_task)

    # --- Master task ---
    master_combiner_name = f"{base_task.name}_master_combiner"
    master_head_name = f"{base_task.name}_master_head"

    master_module_pool = nn.ModuleDict(dict(shared_modules))
    master_module_pool[master_combiner_name] = SliceCombinerModule()
    master_module_pool[master_head_name] = nn.Linear(head_dim, 2)

    # The master task collects all slice outputs through the combiner
    # and makes a final prediction
    # Build ops: base ops + combiner + master head
    combiner_op = Operation(
        module_name=master_combiner_name,
        inputs=["__output_dict__"],  # Special: combiner reads entire output
        name=master_combiner_name,
    )
    master_head_op = Operation(
        module_name=master_head_name,
        inputs=[master_combiner_name],
        name=master_head_name,
    )

    master_task = Task(
        name=base_task.name,
        module_pool=master_module_pool,
        op_sequence=list(base_ops) + [combiner_op, master_head_op],
        scorer=base_task.scorer,
        loss_func=base_task.loss_func,
        output_func=base_task.output_func,
    )
    tasks.append(master_task)

    return tasks


class SliceAwareClassifier(MultitaskClassifier):
    """Classifier with per-slice indicator and predictor heads.

    Extends MultitaskClassifier by automatically constructing slice-specific
    tasks. For each slice, an indicator head detects membership and a
    predictor head specializes predictions. A master head combines all
    slice representations via attention.

    Args:
        base_architecture: Shared feature extractor (nn.Module).
        head_dim: Output dimension of base_architecture.
        slice_names: Names of data slices (matching SF names).
        input_data_key: Key for input features in X_dict.
        task_name: Name of the base classification task.
        scorer: Evaluation scorer.
        **multitask_kwargs: Additional MultitaskClassifier arguments.
    """

    def __init__(
        self,
        base_architecture: nn.Module,
        head_dim: int,
        slice_names: List[str],
        input_data_key: str = "input_data",
        task_name: str = "task",
        scorer: Optional[Scorer] = None,
        **multitask_kwargs: Any,
    ) -> None:
        scorer = scorer or Scorer(metrics=["accuracy", "f1"])

        # Build the base task
        base_module_pool = nn.ModuleDict({
            "base_encoder": base_architecture,
            f"{task_name}_head": nn.Linear(head_dim, 2),
        })

        base_op_sequence = [
            Operation(
                module_name="base_encoder",
                inputs=[("_input_", input_data_key)],
                name="base_encoder",
            ),
            Operation(
                module_name=f"{task_name}_head",
                inputs=["base_encoder"],
                name=f"{task_name}_head",
            ),
        ]

        base_task = Task(
            name=task_name,
            module_pool=base_module_pool,
            op_sequence=base_op_sequence,
            scorer=scorer,
        )

        self._base_task = base_task
        self._slice_names = list(slice_names)
        self._task_name = task_name
        self._input_data_key = input_data_key

        # Convert to slice-aware tasks
        slice_tasks = convert_to_slice_tasks(base_task, slice_names)

        super().__init__(tasks=slice_tasks, **multitask_kwargs)

    def make_slice_dataloader(
        self,
        dataset: DictDataset,
        S: np.recarray,
        **dataloader_kwargs: Any,
    ) -> DictDataLoader:
        """Create a slice-aware DictDataLoader.

        Augments the dataset with per-slice indicator and predictor labels,
        then wraps it in a DictDataLoader.

        Args:
            dataset: Base DictDataset with features and labels.
            S: Slice matrix (recarray) from PandasSFApplier.
            **dataloader_kwargs: Arguments for DictDataLoader (batch_size, etc.).

        Returns:
            DictDataLoader with slice-specific labels added.
        """
        dataloader = DictDataLoader(dataset, **dataloader_kwargs)
        add_slice_labels(dataloader, self._base_task, S)
        return dataloader

    @torch.no_grad()
    def score_slices(
        self,
        dataloaders: List[DictDataLoader],
        as_dataframe: bool = False,
    ) -> Union[Dict[str, float], pd.DataFrame]:
        """Evaluate model performance per slice.

        Uses the master head (not individual slice heads) for predictions,
        evaluating against slice-specific predictor labels. This shows how
        the unified model performs on each critical data subset.

        Args:
            dataloaders: List of DictDataLoaders with slice labels.
            as_dataframe: If True, return results as a DataFrame.

        Returns:
            Per-slice metrics as dict or DataFrame.
        """
        self.eval()

        # Build remap: map slice pred labels -> base task (master head)
        remap_labels: Dict[str, Optional[str]] = {}
        all_slice_names = self._slice_names + ["base"]

        for slice_name in all_slice_names:
            pred_key = f"{self._task_name}_slice:{slice_name}_pred"
            remap_labels[pred_key] = self._task_name
            # Exclude indicator labels from scoring
            ind_key = f"{self._task_name}_slice:{slice_name}_ind"
            remap_labels[ind_key] = None

        return self.score(
            dataloaders,
            remap_labels=remap_labels,
            as_dataframe=as_dataframe,
        )
