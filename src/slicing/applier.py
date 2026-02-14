"""Apply slicing functions to datasets to produce slice membership matrices.

The PandasSFApplier takes a list of SlicingFunctions and applies them
across a pandas DataFrame, producing a numpy recarray where each column
indicates membership in the corresponding slice.
"""

import logging
from typing import List

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.slicing.slicing_function import SlicingFunction

logger = logging.getLogger(__name__)


class PandasSFApplier:
    """Applies slicing functions to a pandas DataFrame.

    Produces a numpy recarray of shape [n_examples, n_sfs] with binary
    slice membership indicators and named columns matching SF names.

    Args:
        sfs: List of SlicingFunction objects to apply.
    """

    def __init__(self, sfs: List[SlicingFunction]) -> None:
        self.sfs = sfs

    def apply(
        self,
        df: pd.DataFrame,
        progress_bar: bool = True,
        fault_tolerant: bool = False,
    ) -> np.recarray:
        """Apply all slicing functions to a DataFrame.

        Args:
            df: Input DataFrame where each row is a data point.
            progress_bar: Whether to display a progress bar.
            fault_tolerant: If True, skip erroring SFs instead of raising.

        Returns:
            A numpy recarray of shape [n_examples, n_sfs] with binary
            indicators. Columns are named after each SlicingFunction.
        """
        n_examples = len(df)
        n_sfs = len(self.sfs)

        labels = np.zeros((n_examples, n_sfs), dtype=np.int64)

        iterator = tqdm(df.iterrows(), total=n_examples, disable=not progress_bar)
        for i, (_, row) in enumerate(iterator):
            for j, sf in enumerate(self.sfs):
                try:
                    labels[i, j] = sf(row)
                except Exception as e:
                    if fault_tolerant:
                        logger.warning(
                            "SF %s failed on example %d: %s", sf.name, i, e
                        )
                        labels[i, j] = 0
                    else:
                        raise

        # Convert to recarray with named fields
        sf_names = [sf.name for sf in self.sfs]
        dtype = np.dtype([(name, np.int64) for name in sf_names])
        recarray = np.recarray(n_examples, dtype=dtype)
        for j, name in enumerate(sf_names):
            recarray[name] = labels[:, j]

        logger.info(
            "Applied %d slicing functions to %d examples", n_sfs, n_examples
        )
        return recarray
