"""
Fold-safe dataset and dynamic padding pipeline for Name That LLM.
"""

from typing import Optional, List, Dict
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase


class NameThatLLMDataset(Dataset):
    """
    Torch Dataset for Name That LLM.
    Stores pre-tokenized sequences without padding to enable dynamic batch-level padding.
    """

    def __init__(
        self,
        texts: List[str],
        labels: Optional[List[int]] = None,
        tokenizer: Optional[PreTrainedTokenizerBase] = None,
        max_length: int = 384,
    ):
        self.texts = list(texts)
        self.labels = list(labels) if labels is not None else None
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Pre-tokenize to integer lists without padding for efficiency
        self.encoded = [
            self.tokenizer(
                str(t),
                truncation=True,
                max_length=self.max_length,
                add_special_tokens=True,
            )
            for t in self.texts
        ]

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {
            "input_ids": self.encoded[idx]["input_ids"],
            "attention_mask": self.encoded[idx]["attention_mask"],
        }
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


class DynamicPadCollator:
    """
    Dynamic batch padding collator.
    Pads input_ids and attention_mask to the maximum length within each batch.
    """

    def __init__(self, pad_token_id: int = 0):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: List[Dict[str, any]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)

        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        has_labels = "labels" in batch[0]

        for item in batch:
            input_ids = item["input_ids"]
            attention_mask = item["attention_mask"]
            pad_len = max_len - len(input_ids)

            batch_input_ids.append(input_ids + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(attention_mask + [0] * pad_len)
            if has_labels:
                batch_labels.append(item["labels"])

        collated = {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
        }
        if has_labels:
            collated["labels"] = torch.tensor(batch_labels, dtype=torch.long)

        return collated

