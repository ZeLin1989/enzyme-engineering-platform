"""Track-specific supervised activity heads trained only from experimental labels."""
from __future__ import annotations

import torch
from torch import nn


class ActivityHead(nn.Module):
    def __init__(self, hidden_size: int, dropout: float = 0.15):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(hidden_size * 4, 512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, wt_embedding, variant_embedding):
        delta = variant_embedding - wt_embedding
        features = torch.cat([wt_embedding, variant_embedding, delta, delta.abs()], dim=-1)
        return self.network(features).squeeze(-1)


class ActivityPredictor:
    def __init__(self, checkpoint_path: str, scorer):
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        metadata = payload["metadata"]
        if metadata["model_name"] != scorer.config.model_name:
            raise ValueError("活性头训练时使用的 ESM-2 模型与当前加载模型不一致")
        self.metadata = metadata
        self.scorer = scorer
        self.model = ActivityHead(int(metadata["hidden_size"]))
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()

    @torch.inference_mode()
    def predict(self, wild_type: str, variants: list[str]):
        cache = {wild_type: self.scorer.embed_sequence(wild_type)}
        wt_embedding = cache[wild_type].unsqueeze(0)
        predictions = []
        for variant in variants:
            if variant not in cache:
                cache[variant] = self.scorer.embed_sequence(variant)
            variant_embedding = cache[variant].unsqueeze(0)
            prediction_z = self.model(wt_embedding, variant_embedding).item()
            prediction = prediction_z * float(self.metadata["target_std_train"]) + float(self.metadata["target_mean_train"])
            predictions.append(float(prediction))
        return predictions

    @torch.inference_mode()
    def predict_pairs(self, pairs: list[tuple[str, str]]):
        cache = {}
        for wild_type, variant in pairs:
            if wild_type not in cache:
                cache[wild_type] = self.scorer.embed_sequence(wild_type)
            if variant not in cache:
                cache[variant] = self.scorer.embed_sequence(variant)
        predictions = []
        for wild_type, variant in pairs:
            prediction_z = self.model(cache[wild_type].unsqueeze(0), cache[variant].unsqueeze(0)).item()
            prediction = prediction_z * float(self.metadata["target_std_train"]) + float(self.metadata["target_mean_train"])
            predictions.append(float(prediction))
        return predictions
