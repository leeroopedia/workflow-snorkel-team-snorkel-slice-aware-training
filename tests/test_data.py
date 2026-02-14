"""Tests for DictDataset and DictDataLoader."""

import torch

from src.data.dict_dataset import DictDataLoader, DictDataset


def test_dict_dataset_from_tensors():
    """Test creating a DictDataset from raw tensors."""
    X = torch.randn(10, 4)
    Y = torch.randint(0, 2, (10,))

    ds = DictDataset.from_tensors(X, Y, split="train")
    assert len(ds) == 10
    x, y = ds[0]
    assert "input_data" in x
    assert "task" in y


def test_dict_dataloader():
    """Test iterating a DictDataLoader."""
    X = torch.randn(20, 4)
    Y = torch.randint(0, 2, (20,))

    ds = DictDataset.from_tensors(X, Y, split="train")
    dl = DictDataLoader(ds, batch_size=8)

    batch_count = 0
    for X_dict, Y_dict in dl:
        assert "input_data" in X_dict
        assert "task" in Y_dict
        batch_count += 1

    assert batch_count == 3  # ceil(20/8)


if __name__ == "__main__":
    test_dict_dataset_from_tensors()
    test_dict_dataloader()
    print("All data tests passed!")
