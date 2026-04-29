from __future__ import annotations

from contextlib import nullcontext
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):
    """Small convolution helper reused by the clean-room TAPP block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class ThresholdAttentionMechanism(nn.Module):
    """Threshold Attention Mechanism used by TAPP."""

    def __init__(self, in_channels: int, num_levels: int = 200) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_levels = num_levels

        self.query = nn.Linear(in_channels, in_channels, bias=False)
        self.key = nn.Linear(in_channels, in_channels, bias=False)
        self.value = nn.Linear(in_channels, in_channels, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        num_positions = height * width
        autocast_ctx = torch.cuda.amp.autocast(enabled=False) if x.is_cuda else nullcontext()

        with autocast_ctx:
            x_float = x.float()
            features = x_float.reshape(batch_size, channels, num_positions)
            min_per_channel = features.amin(dim=-1, keepdim=True)
            max_per_channel = features.amax(dim=-1, keepdim=True)
            value_span = (max_per_channel - min_per_channel).clamp_min(1e-6)

            level_index = torch.arange(
                1,
                self.num_levels + 1,
                device=x.device,
                dtype=x_float.dtype,
            ).view(1, 1, self.num_levels)
            threshold_features = (
                value_span / (2.0 * self.num_levels) * (2.0 * level_index - 1.0)
                + min_per_channel
            ).transpose(1, 2)

            query = self.query(threshold_features)
            key = self.key(threshold_features)
            value = self.value(threshold_features)

            attention = torch.matmul(query, key.transpose(-1, -2))
            attention = torch.softmax(attention, dim=-1)
            attended_levels = torch.matmul(attention, value)

            positions = torch.floor(
                (features - min_per_channel) / value_span * self.num_levels
            ).long()
            positions = positions.clamp_(0, self.num_levels - 1)

            attended_levels_t = attended_levels.transpose(1, 2)
            restored = torch.gather(attended_levels_t, dim=2, index=positions)
            output = restored.reshape(batch_size, channels, height, width)

        return output.to(dtype=x.dtype)


class _FactorizedDilatedDepthwiseBranch(nn.Module):
    """Depthwise factorized branch from the paper-style TAPP block."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        dilation = kernel_size
        horizontal_padding = dilation * (kernel_size - 1) // 2
        vertical_padding = dilation * (kernel_size - 1) // 2

        self.branch = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=(1, kernel_size),
                padding=(0, horizontal_padding),
                dilation=(1, dilation),
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=(kernel_size, 1),
                padding=(vertical_padding, 0),
                dilation=(dilation, 1),
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.branch(x)


class TAPP(nn.Module):
    """Threshold Attention Pyramid Pooling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_levels: int = 200,
        dilations: Iterable[int] = (4, 6, 8),
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_levels = num_levels
        self.dilations = tuple(dilations)

        self.reduce = ConvBNReLU(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.tam = ThresholdAttentionMechanism(out_channels, num_levels=num_levels)

        self.tam_project = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.gap_project = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.dilated_branches = nn.ModuleList(
            _FactorizedDilatedDepthwiseBranch(out_channels, out_channels, kernel_size=dilation)
            for dilation in self.dilations
        )
        self.fuse = ConvBNReLU(
            out_channels * (len(self.dilations) + 2),
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, height, width = x.shape
        reduced = self.reduce(x)

        global_feature = F.adaptive_avg_pool2d(reduced, output_size=1)
        gap_branch = self.gap_project(global_feature)
        gap_branch = F.interpolate(
            gap_branch,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )

        cosine_gate = F.cosine_similarity(reduced, global_feature, dim=1, eps=1e-6).unsqueeze(1)
        tam_input = reduced * cosine_gate
        tam_branch = self.tam_project(self.tam(tam_input))

        multi_scale_features = [branch(reduced) for branch in self.dilated_branches]
        fused = torch.cat([tam_branch, gap_branch, *multi_scale_features], dim=1)
        return self.fuse(fused)
