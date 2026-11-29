"""
Automated unit tests for transformer dataset, collation, and inference pipeline.
"""

import torch
import pytest
from transformers import AutoTokenizer
from src.transformer.dataset import NameThatLLMDataset, DynamicPadCollator
from src.transformer.stylefusion import StyleFusionDataset, StyleFusionCollator, DistilBertStyleFusionModel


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


def test_stylefusion_dataset_and_collator():
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    texts = ["First prompt response.", "Second prompt response here with formatting."]
    style_features = torch.randn(2, 47)
    labels = [2, 10]

    dataset = StyleFusionDataset(
        texts=texts,
        stylometric_features=style_features,
        labels=labels,
        tokenizer=tokenizer,
        max_length=64,
    )
    assert len(dataset) == 2

    collator = StyleFusionCollator(pad_token_id=tokenizer.pad_token_id)
    batch = collator([dataset[0], dataset[1]])

    assert "input_ids" in batch
    assert "attention_mask" in batch
    assert "style_features" in batch
    assert "labels" in batch
    assert batch["style_features"].shape == (2, 47)
    assert batch["labels"].shape == (2,)


def test_stylefusion_frozen_model_forward():
    model = DistilBertStyleFusionModel(
        model_name="distilbert-base-uncased",
        num_classes=18,
        num_style_features=47,
        freeze_backbone=True,
    )

    # Verify backbone parameters are frozen
    for param in model.backbone.parameters():
        assert not param.requires_grad

    # Verify fusion head parameters require grad
    for param in model.fusion_head.parameters():
        assert param.requires_grad

    dummy_input_ids = torch.randint(0, 1000, (2, 32))
    dummy_attention_mask = torch.ones((2, 32), dtype=torch.long)
    dummy_style = torch.randn(2, 47)
    dummy_labels = torch.tensor([0, 17], dtype=torch.long)

    out = model(
        input_ids=dummy_input_ids,
        attention_mask=dummy_attention_mask,
        style_features=dummy_style,
        labels=dummy_labels,
    )

    assert "logits" in out
    assert "loss" in out
    assert out["logits"].shape == (2, 18)
    assert out["loss"] is not None
    assert not torch.isnan(out["loss"])
