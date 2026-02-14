"""Tests for slicing function definition and application."""

import numpy as np
import pandas as pd

from src.slicing.applier import PandasSFApplier
from src.slicing.slicing_function import SlicingFunction, slicing_function


def test_slicing_function_basic():
    """Test creating and calling a SlicingFunction."""
    sf = SlicingFunction(
        name="test_sf",
        f=lambda x: 1 if x.value > 5 else 0,
    )
    assert sf.name == "test_sf"

    from types import SimpleNamespace

    assert sf(SimpleNamespace(value=10)) == 1
    assert sf(SimpleNamespace(value=1)) == 0


def test_slicing_function_decorator():
    """Test the slicing_function decorator."""

    @slicing_function()
    def positive(x):
        return 1 if x.value > 0 else 0

    assert isinstance(positive, SlicingFunction)
    assert positive.name == "positive"


def test_pandas_sf_applier():
    """Test applying slicing functions to a DataFrame."""

    @slicing_function()
    def high_value(x):
        return 1 if x.value > 5 else 0

    @slicing_function()
    def even_value(x):
        return 1 if x.value % 2 == 0 else 0

    df = pd.DataFrame({"value": [1, 4, 7, 10]})
    applier = PandasSFApplier([high_value, even_value])
    S = applier.apply(df, progress_bar=False)

    assert isinstance(S, np.recarray)
    assert S.shape == (4, 2)
    assert "high_value" in S.dtype.names
    assert "even_value" in S.dtype.names

    # value=1: not high, not even
    assert S["high_value"][0] == 0
    assert S["even_value"][0] == 0

    # value=10: high and even
    assert S["high_value"][3] == 1
    assert S["even_value"][3] == 1


if __name__ == "__main__":
    test_slicing_function_basic()
    test_slicing_function_decorator()
    test_pandas_sf_applier()
    print("All slicing tests passed!")
