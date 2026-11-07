"""
Automated unit tests for transformer dataset, collation, and inference pipeline.
"""

import torch
import pytest
from transformers import AutoTokenizer
from src.transformer.dataset import NameThatLLMDataset, DynamicPadCollator


def test_dataset_and_dynamic_padding():
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    texts = [
        "Short text.",
        "A significantly longer text sentence with much more detail and tokens for batch dynamic padding test.",
        "Medium length sample text.",
    ]
    labels = [0, 5, 17]

    dataset = NameThatLLMDataset(texts, labels, tokenizer=tokenizer, max_length=128)
    assert len(dataset) == 3

    collator = DynamicPadCollator(pad_token_id=tokenizer.pad_token_id)
    batch = collator([dataset[0], dataset[1], dataset[2]])

    assert "input_ids" in batch
    assert "attention_mask" in batch
    assert "labels" in batch

    # Check that shapes are equal across the batch
    assert batch["input_ids"].shape[0] == 3
    assert batch["attention_mask"].shape[0] == 3
    assert batch["labels"].shape[0] == 3
    assert batch["input_ids"].shape[1] == batch["attention_mask"].shape[1]

    # Verify dynamic padding: length matches the longest item in the batch
    max_len = max(len(dataset[i]["input_ids"]) for i in range(3))
    assert batch["input_ids"].shape[1] == max_len

