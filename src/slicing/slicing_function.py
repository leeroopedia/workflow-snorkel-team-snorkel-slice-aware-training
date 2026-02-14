"""Slicing functions that identify critical data subsets.

A SlicingFunction takes a data point and returns a binary indicator:
1 if the data point belongs to the slice, 0 otherwise.

Example:
    @slicing_function()
    def short_text(x):
        return 1 if len(x.text) < 20 else 0
"""

import logging
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class SlicingFunction:
    """A function that identifies whether data points belong to a slice.

    Args:
        name: Unique identifier for this slicing function.
        f: A callable that takes a data point and returns 1 (in slice) or 0 (not in slice).
        resources: Optional dictionary of external resources accessible within f.
        pre: Optional list of preprocessor callables to apply before f.
    """

    def __init__(
        self,
        name: str,
        f: Callable[..., int],
        resources: Optional[Dict[str, Any]] = None,
        pre: Optional[List[Callable]] = None,
    ) -> None:
        self.name = name
        self.f = f
        self.resources = resources or {}
        self.pre = pre or []

    def __call__(self, x: Any) -> int:
        """Apply the slicing function to a data point.

        Args:
            x: A data point (e.g., a pandas Series or SimpleNamespace).

        Returns:
            1 if the data point is in the slice, 0 otherwise.
        """
        # Apply preprocessors
        for preprocessor in self.pre:
            x = preprocessor(x)

        # Call the slicing function with resources
        if self.resources:
            return self.f(x, **self.resources)
        return self.f(x)

    def __repr__(self) -> str:
        return f"SlicingFunction({self.name})"


class slicing_function:
    """Decorator to create a SlicingFunction from a plain function.

    Args:
        name: Optional name override (defaults to function name).
        resources: Optional dictionary of external resources.
        pre: Optional list of preprocessors.

    Example:
        @slicing_function()
        def short_text(x):
            return 1 if len(x.text) < 20 else 0

        @slicing_function(name="custom_name", resources={"threshold": 10})
        def short_text_custom(x, threshold):
            return 1 if len(x.text) < threshold else 0
    """

    def __init__(
        self,
        name: Optional[str] = None,
        resources: Optional[Dict[str, Any]] = None,
        pre: Optional[List[Callable]] = None,
    ) -> None:
        self.name = name
        self.resources = resources
        self.pre = pre

    def __call__(self, f: Callable[..., int]) -> SlicingFunction:
        """Wrap a function as a SlicingFunction.

        Args:
            f: The slicing logic function.

        Returns:
            A SlicingFunction instance.
        """
        name = self.name or f.__name__
        return SlicingFunction(
            name=name,
            f=f,
            resources=self.resources,
            pre=self.pre,
        )
