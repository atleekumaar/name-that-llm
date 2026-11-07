"""
Model definitions and initialization for transformer classifiers.
"""

from typing import Dict, Optional
import torch
from transformers import AutoModelForSequenceClassification, AutoConfig


def get_transformer_model(
    model_name: str = "distilbert-base-uncased",
    num_labels: int = 18,
    id2label: Optional[Dict[int, str]] = None,
    label2id: Optional[Dict[str, int]] = None,
) -> torch.nn.Module:
    """
    Instantiate a pretrained transformer sequence classification model.
    """
    config = AutoConfig.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        config=config,
    )
    return model

