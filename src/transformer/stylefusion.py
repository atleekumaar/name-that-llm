"""
E17 StyleFusion Architecture:
Combines Transformer contextual embeddings with dense Stylometric features.
Supports frozen backbone (E17-A) and partial fine-tuning (E17-B).
"""

from typing import Optional, List, Dict
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerBase


class StyleFusionDataset(Dataset):
    """
    Fold-safe Dataset for StyleFusion.
    Stores pre-tokenized token ids, attention masks, and fold-scaled stylometric features.
    """

    def __init__(
        self,
        texts: List[str],
        stylometric_features: torch.Tensor,
        labels: Optional[List[int]] = None,
        tokenizer: Optional[PreTrainedTokenizerBase] = None,
        max_length: int = 256,
    ):
        self.texts = list(texts)
        self.labels = list(labels) if labels is not None else None
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        if isinstance(stylometric_features, torch.Tensor):
            self.stylometric_features = stylometric_features.clone().detach().to(torch.float32)
        else:
            self.stylometric_features = torch.tensor(stylometric_features, dtype=torch.float32)

        assert len(self.texts) == len(self.stylometric_features), (
            f"Texts length ({len(self.texts)}) does not match stylometric features ({len(self.stylometric_features)})"
        )

        # Pre-tokenize without padding for dynamic collation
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
            "style_features": self.stylometric_features[idx],
        }
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


class StyleFusionCollator:
    """
    Dynamic batch padding collator for StyleFusion.
    Pads input_ids and attention_mask to maximum length within batch,
    and stacks style feature tensors.
    """

    def __init__(self, pad_token_id: int = 0):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: List[Dict[str, any]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)

        batch_input_ids = []
        batch_attention_mask = []
        batch_style = []
        batch_labels = []

        has_labels = "labels" in batch[0]

        for item in batch:
            input_ids = item["input_ids"]
            attention_mask = item["attention_mask"]
            pad_len = max_len - len(input_ids)

            batch_input_ids.append(input_ids + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(attention_mask + [0] * pad_len)
            batch_style.append(item["style_features"])

            if has_labels:
                batch_labels.append(item["labels"])

        collated = {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "style_features": torch.stack(batch_style, dim=0),
        }
        if has_labels:
            collated["labels"] = torch.tensor(batch_labels, dtype=torch.long)

        return collated


class DistilBertStyleFusionModel(nn.Module):
    """
    StyleFusion Model: DistilBERT backbone + Stylometric Feature Fusion Head.
    Supports freezing the transformer backbone for low-thermal, efficient training.
    """

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        num_classes: int = 18,
        num_style_features: int = 47,
        freeze_backbone: bool = True,
        dropout_rate: float = 0.2,
        hidden_fusion_dim: int = 256,
    ):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        self.transformer_hidden_dim = self.backbone.config.hidden_size  # 768 for distilbert
        self.num_style_features = num_style_features
        self.freeze_backbone = freeze_backbone

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # Fusion classification head
        fusion_input_dim = self.transformer_hidden_dim + num_style_features
        self.fusion_head = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_fusion_dim),
            nn.LayerNorm(hidden_fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_fusion_dim, num_classes),
        )

        self.loss_fn = nn.CrossEntropyLoss()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        style_features: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ):
        if self.freeze_backbone:
            with torch.no_grad():
                transformer_out = self.backbone(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                cls_embedding = transformer_out.last_hidden_state[:, 0, :]
        else:
            transformer_out = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            cls_embedding = transformer_out.last_hidden_state[:, 0, :]

        # Concatenate CLS token embedding with stylometric features
        fused = torch.cat([cls_embedding, style_features], dim=-1)
        logits = self.fusion_head(fused)

        loss = None
        if labels is not None:
            loss = self.loss_fn(logits, labels)

        return {"loss": loss, "logits": logits, "fused_features": fused}

