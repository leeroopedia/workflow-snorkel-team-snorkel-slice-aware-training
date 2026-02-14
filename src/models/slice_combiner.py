"""Attention-based module for combining slice-specific representations.

The SliceCombinerModule reweights slice-specific predictions using
learned attention that combines slice indicator confidence with
predictor confidence scores.
"""

import logging
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

logger = logging.getLogger(__name__)


class SliceCombinerModule(nn.Module):
    """Combines slice-specific representations via attention.

    For each data point, computes attention weights from slice indicator
    predictions and predictor confidence scores, then produces a weighted
    sum of slice-specific feature representations.

    Args:
        slice_ind_key: Suffix identifying indicator head operations.
        slice_pred_key: Suffix identifying predictor head operations.
        slice_pred_feat_key: Suffix identifying predictor feature operations.
        temperature: Softmax temperature for attention computation.
    """

    def __init__(
        self,
        slice_ind_key: str = "_ind_head",
        slice_pred_key: str = "_pred_head",
        slice_pred_feat_key: str = "_pred_transform",
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.slice_ind_key = slice_ind_key
        self.slice_pred_key = slice_pred_key
        self.slice_pred_feat_key = slice_pred_feat_key
        self.temperature = temperature

    def forward(self, output_dict: Dict[str, Any]) -> Tensor:
        """Combine slice representations using attention.

        Extracts indicator logits, predictor logits, and predictor features
        from the output_dict by suffix matching. Computes attention as:
            weights = softmax(indicator_probs * predictor_confidence / T)
        and returns the weighted sum of predictor features.

        Args:
            output_dict: Dictionary of operation outputs from forward pass.

        Returns:
            Combined feature tensor of shape [batch_size, head_dim].
        """
        # Collect slice operations by suffix
        ind_keys = sorted(
            k for k in output_dict if k.endswith(self.slice_ind_key)
        )
        pred_keys = sorted(
            k for k in output_dict if k.endswith(self.slice_pred_key)
        )
        feat_keys = sorted(
            k for k in output_dict if k.endswith(self.slice_pred_feat_key)
        )

        if not ind_keys or not pred_keys or not feat_keys:
            raise ValueError(
                "SliceCombinerModule requires indicator, predictor, and "
                "feature operations in output_dict"
            )

        # Indicator probabilities: P(in_slice) from each indicator head
        # Shape per key: [batch_size, 2] -> take positive class
        ind_probs = []
        for key in ind_keys:
            logits = output_dict[key]
            probs = F.softmax(logits, dim=1)
            ind_probs.append(probs[:, 1])  # P(in_slice)
        # [batch_size, n_slices]
        ind_probs_tensor = torch.stack(ind_probs, dim=1)

        # Predictor confidence: max probability from each predictor head
        pred_confidences = []
        for key in pred_keys:
            logits = output_dict[key]
            probs = F.softmax(logits, dim=1)
            confidence, _ = probs.max(dim=1)
            pred_confidences.append(confidence)
        # [batch_size, n_slices]
        pred_conf_tensor = torch.stack(pred_confidences, dim=1)

        # Attention weights
        attention_scores = ind_probs_tensor * pred_conf_tensor / self.temperature
        attention_weights = F.softmax(attention_scores, dim=1)
        # [batch_size, n_slices, 1]
        attention_weights = attention_weights.unsqueeze(2)

        # Predictor features
        features = []
        for key in feat_keys:
            features.append(output_dict[key])
        # [batch_size, n_slices, head_dim]
        features_tensor = torch.stack(features, dim=1)

        # Weighted sum
        combined = (attention_weights * features_tensor).sum(dim=1)
        return combined
