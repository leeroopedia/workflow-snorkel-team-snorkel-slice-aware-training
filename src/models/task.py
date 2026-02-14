"""Task and Operation abstractions for multi-task learning.

A Task defines a computation graph (operation sequence) over a shared
module pool, along with its loss function, output function, and scorer.
Operations represent individual forward-pass steps that reference modules
by name.
"""

import logging
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.evaluation.scorer import Scorer

logger = logging.getLogger(__name__)


class Operation:
    """A single computation step in a task's forward pass.

    Args:
        module_name: Name of the module in the task's module_pool.
        inputs: Input sources: either field names from X_dict (str) or
            references to previous operation outputs as (op_name, field_key).
        name: Optional operation name (defaults to module_name).
    """

    def __init__(
        self,
        module_name: str,
        inputs: Sequence[Union[str, Tuple[str, str]]],
        name: Optional[str] = None,
    ) -> None:
        self.module_name = module_name
        self.inputs = inputs
        self.name = name or module_name

    def __repr__(self) -> str:
        return f"Operation(name={self.name}, module={self.module_name})"


class Task:
    """A named task with a computation graph, loss, and evaluation logic.

    A Task binds a set of neural network modules (module_pool) to an
    ordered sequence of Operations that define the forward pass. Each task
    has its own loss function, output function, and evaluation scorer.

    Args:
        name: Unique task name (must match keys in Y_dict for training).
        module_pool: nn.ModuleDict mapping module names to nn.Module instances.
        op_sequence: Ordered list of Operations defining the forward pass.
        scorer: Scorer instance for evaluation metrics.
        loss_func: Loss function (defaults to F.cross_entropy).
        output_func: Output transformation (defaults to softmax over dim=1).
    """

    def __init__(
        self,
        name: str,
        module_pool: nn.ModuleDict,
        op_sequence: Sequence[Operation],
        scorer: Optional[Scorer] = None,
        loss_func: Optional[Callable[..., Tensor]] = None,
        output_func: Optional[Callable[..., Tensor]] = None,
    ) -> None:
        self.name = name
        self.module_pool = module_pool
        self.op_sequence = list(op_sequence)
        self.scorer = scorer or Scorer(metrics=["accuracy"])
        self.loss_func = loss_func or F.cross_entropy
        self.output_func = output_func or partial(F.softmax, dim=1)

    def __repr__(self) -> str:
        return (
            f"Task(name={self.name}, "
            f"ops={[op.name for op in self.op_sequence]})"
        )
