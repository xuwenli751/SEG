from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tapp import ThresholdAttentionMechanism


class AFEM(nn.Module):
    """Attentional Feature Enhancement Module."""

    def __init__(self, in_channels: int, num_levels: int = 200, reduction: int = 16) -> None:
        super().__init__()
        hidden_channels = max(in_channels // reduction, 1)

        self.in_channels = in_channels
        self.num_levels = num_levels
        self.reduction = reduction

        self.fc1 = nn.Linear(in_channels, hidden_channels, bias=False)
        self.fc2 = nn.Linear(hidden_channels, in_channels, bias=False)
        self.tam = ThresholdAttentionMechanism(in_channels, num_levels=num_levels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, _, _ = x.shape
        autocast_ctx = torch.cuda.amp.autocast(enabled=False) if x.is_cuda else nullcontext()

        with autocast_ctx:
            x_float = x.float()
            global_feature = F.adaptive_avg_pool2d(x_float, output_size=1).reshape(batch_size, channels)

            channel_scale = self.fc2(F.relu(self.fc1(global_feature), inplace=True))
            channel_scale = torch.sigmoid(channel_scale).view(batch_size, channels, 1, 1)

            cosine_gate = F.cosine_similarity(
                x_float,
                global_feature.view(batch_size, channels, 1, 1),
                dim=1,
                eps=1e-6,
            ).unsqueeze(1)
            tam_input = x_float * cosine_gate
            tam_output = self.tam(tam_input)
            output = x_float + tam_output * channel_scale

        return output.to(dtype=x.dtype)
