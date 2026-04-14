"""Clean-room TANet reproduction from the paper.

Paper:
Threshold Attention Network for Semantic Segmentation of Remote Sensing Images
https://arxiv.org/abs/2501.07984

This file intentionally does not modify any existing model code in the repo.
It adds a standalone paper-style TANet implementation with explicit shape
annotations so each module's input/output format is easy to inspect.
"""

from __future__ import annotations

from typing import Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def _resolve_resnet101_weights(backbone_pretrained: bool):
    """Handle both old and new torchvision weight APIs."""
    if not backbone_pretrained:
        return None
    try:
        return models.ResNet101_Weights.IMAGENET1K_V1
    except AttributeError:
        return True


class ConvBNReLU(nn.Sequential):
    """A small helper block used by the clean-room reproduction."""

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
    """Threshold Attention Mechanism (TAM).

    Input:
        x: [B, C, H, W]

    Output:
        out: [B, C, H, W]

    Paper-aligned tensor flow:
        F   : [B, C, N]      where N = H * W
        T   : [B, L, C]      threshold-bin representatives
        Q/K/V: [B, L, C]     threshold-level query/key/value
        A   : [B, L, C]      threshold attention response
        P   : [B, C, N]      discretized bin index per pixel
        out : [B, C, H, W]   restored pixel layout

    Engineering note:
    The paper's Eq. (7) uses ``2L`` during discretization, while Eq. (8) and
    the attention matrix use ``L`` bins. To keep the recovery step internally
    consistent, this reproduction discretizes to ``L`` bins and clamps indices
    into ``[0, L - 1]`` before restoring spatial positions.
    """

    def __init__(self, in_channels: int, num_levels: int = 200) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_levels = num_levels

        # Q/K/V projection matrices in the paper are C x C linear maps.
        self.query = nn.Linear(in_channels, in_channels, bias=False)
        self.key = nn.Linear(in_channels, in_channels, bias=False)
        self.value = nn.Linear(in_channels, in_channels, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply threshold attention to a feature map.

        Args:
            x: Tensor with shape [B, C, H, W].

        Returns:
            Tensor with shape [B, C, H, W].
        """
        batch_size, channels, height, width = x.shape
        num_positions = height * width

        # F: [B, C, N]
        features = x.reshape(batch_size, channels, num_positions)

        # Per-sample, per-channel min/max for the threshold quantization step.
        min_per_channel = features.amin(dim=-1, keepdim=True)  # [B, C, 1]
        max_per_channel = features.amax(dim=-1, keepdim=True)  # [B, C, 1]
        value_span = (max_per_channel - min_per_channel).clamp_min(1e-6)

        # T: [B, C, L] -> [B, L, C]
        level_index = torch.arange(
            1,
            self.num_levels + 1,
            device=x.device,
            dtype=x.dtype,
        ).view(1, 1, self.num_levels)
        threshold_features = (
            value_span / (2.0 * self.num_levels) * (2.0 * level_index - 1.0)
            + min_per_channel
        )
        threshold_features = threshold_features.transpose(1, 2)  # [B, L, C]

        # Q/K/V: [B, L, C]
        query = self.query(threshold_features)
        key = self.key(threshold_features)
        value = self.value(threshold_features)

        # Relationship matrix and row-wise softmax: [B, L, L]
        attention = torch.matmul(query, key.transpose(-1, -2))
        attention = torch.softmax(attention, dim=-1)

        # A: [B, L, C]
        attended_levels = torch.matmul(attention, value)

        # P: [B, C, N], each pixel chooses one threshold bin.
        positions = torch.floor(
            (features - min_per_channel) / value_span * self.num_levels
        ).long()
        positions = positions.clamp_(0, self.num_levels - 1)

        # Eq. (8) can be implemented by gather instead of materializing a huge
        # one-hot matrix. This is mathematically equivalent to A'^T @ one_hot(P).
        attended_levels_t = attended_levels.transpose(1, 2)  # [B, C, L]
        restored = torch.gather(attended_levels_t, dim=2, index=positions)

        # out: [B, C, H, W]
        return restored.reshape(batch_size, channels, height, width)


class AFEM(nn.Module):
    """Attentional Feature Enhancement Module.

    Input:
        x: [B, C, H, W]

    Output:
        out: [B, C, H, W]

    Branch layout in this reproduction:
        1. Channel attention branch:
           GAP [B, C, 1, 1] -> FC -> FC -> scale [B, C, 1, 1]
        2. Threshold attention branch:
           cosine gate [B, 1, H, W] -> gated features [B, C, H, W]
           -> TAM -> [B, C, H, W]
        3. Residual branch:
           identity [B, C, H, W]

    Output:
        residual + channel_scale * TAM(cosine_gated_features)
    """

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
        """Enhance a shallow feature map with channel and threshold attention.

        Args:
            x: Tensor with shape [B, C, H, W].

        Returns:
            Tensor with shape [B, C, H, W].
        """
        batch_size, channels, _, _ = x.shape

        # GAP feature vector used by both the channel attention branch and the
        # cosine gate branch: [B, C]
        global_feature = F.adaptive_avg_pool2d(x, output_size=1).reshape(batch_size, channels)

        # Channel attention branch: [B, C] -> [B, C, 1, 1]
        channel_scale = self.fc2(F.relu(self.fc1(global_feature), inplace=True))
        channel_scale = torch.sigmoid(channel_scale).view(batch_size, channels, 1, 1)

        # Cosine branch:
        # 1. Compare each spatial feature vector with the global descriptor.
        # 2. Produce a spatial gate [B, 1, H, W].
        # 3. Reweight the original features before entering TAM.
        cosine_gate = F.cosine_similarity(
            x,
            global_feature.view(batch_size, channels, 1, 1),
            dim=1,
            eps=1e-6,
        ).unsqueeze(1)
        tam_input = x * cosine_gate
        tam_output = self.tam(tam_input)

        # Residual branch keeps the original feature map shape unchanged.
        return x + tam_output * channel_scale


class _FactorizedDilatedDepthwiseBranch(nn.Module):
    """Depthwise factorized branch used by TAPP.

    The paper states that TAPP uses depthwise ``1 x k`` and ``k x 1`` dilated
    convolutions, where ``k`` is also the dilation rate.
    """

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
    """Threshold Attention Pyramid Pooling.

    Input:
        x: [B, C_in, H, W]

    Output:
        out: [B, C_out, H, W]

    Tensor flow:
        reduce        : [B, C_in, H, W] -> [B, C_out, H, W]
        tam branch    : [B, C_out, H, W] -> [B, C_out, H, W]
        gap branch    : [B, C_out, 1, 1] -> [B, C_out, H, W]
        dilated branch: [B, C_out, H, W] -> [B, C_out, H, W] for each k in {4,6,8}
        concat        : [B, 5 * C_out, H, W]
        fuse          : [B, C_out, H, W]
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 256,
        num_levels: int = 200,
        dilations: Iterable[int] = (4, 6, 8),
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_levels = num_levels
        self.dilations = tuple(dilations)

        # Paper figure shows an initial 1x1 conv before splitting into branches.
        self.reduce = ConvBNReLU(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )

        self.tam = ThresholdAttentionMechanism(out_channels, num_levels=num_levels)

        # The paper explicitly labels these as 1x1 conv rather than full CBR.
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
        """Aggregate deep features at multiple scales plus threshold attention.

        Args:
            x: Tensor with shape [B, C_in, H, W].

        Returns:
            Tensor with shape [B, C_out, H, W].
        """
        _, _, height, width = x.shape

        # Shared reduced feature map: [B, C_out, H, W]
        reduced = self.reduce(x)

        # GAP branch:
        # [B, C_out, 1, 1] -> [B, C_out, H, W]
        global_feature = F.adaptive_avg_pool2d(reduced, output_size=1)
        gap_branch = self.gap_project(global_feature)
        gap_branch = F.interpolate(
            gap_branch,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )

        # Cos + TAM branch:
        # cosine gate [B, 1, H, W] -> gated features [B, C_out, H, W]
        cosine_gate = F.cosine_similarity(reduced, global_feature, dim=1, eps=1e-6).unsqueeze(1)
        tam_input = reduced * cosine_gate
        tam_branch = self.tam_project(self.tam(tam_input))

        # Three factorized dilated depthwise branches.
        multi_scale_features = [branch(reduced) for branch in self.dilated_branches]

        # Concatenate five branches, then fuse back to C_out channels.
        fused = torch.cat([tam_branch, gap_branch, *multi_scale_features], dim=1)
        return self.fuse(fused)


class _DilatedResNet101Backbone(nn.Module):
    """ResNet-101 backbone with output stride 8.

    Output feature maps:
        c2: [B,  256, H/4, W/4]   layer1
        c3: [B,  512, H/8, W/8]   layer2
        c4: [B, 1024, H/8, W/8]   layer3 with dilation=2
        c5: [B, 2048, H/8, W/8]   layer4 with dilation=4
    """

    def __init__(self, backbone_pretrained: bool = True) -> None:
        super().__init__()
        weights = _resolve_resnet101_weights(backbone_pretrained)
        try:
            backbone = models.resnet101(
                weights=weights,
                replace_stride_with_dilation=(False, True, True),
            )
        except TypeError:
            backbone = models.resnet101(
                pretrained=bool(weights),
                replace_stride_with_dilation=(False, True, True),
            )

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.relu(self.bn1(self.conv1(x)))  # [B, 64, H/2, W/2]
        x = self.maxpool(x)  # [B, 64, H/4, W/4]

        c2 = self.layer1(x)  # [B, 256, H/4, W/4]
        c3 = self.layer2(c2)  # [B, 512, H/8, W/8]
        c4 = self.layer3(c3)  # [B, 1024, H/8, W/8]
        c5 = self.layer4(c4)  # [B, 2048, H/8, W/8]
        return c2, c3, c4, c5


class _AuxHead(nn.Module):
    """Auxiliary segmentation head attached to backbone block 3."""

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ConvBNReLU(in_channels, 256, kernel_size=3, stride=1, padding=1),
            nn.Dropout2d(p=0.1),
            nn.Conv2d(256, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, output_size: Tuple[int, int]) -> torch.Tensor:
        x = self.block(x)
        return F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)


class TANet(nn.Module):
    """Strict paper-style TANet reproduction.

    Inputs:
        x: [B, 3, H, W]

    Outputs:
        training + use_aux=True:
            (main_logits, aux_logits)
            main_logits: [B, num_classes, H, W]
            aux_logits : [B, num_classes, H, W]
        otherwise:
            main_logits: [B, num_classes, H, W]

    Clean-room assumptions explicitly made here because the paper does not fix
    every low-level channel detail:
        - All three shallow features are aligned to 1/8 resolution by bilinear
          resize before concatenation.
        - Each shallow stage is projected to ``tapp_out_channels`` by a 1x1 CBR.
        - The concatenated shallow tensor is fused back to ``tapp_out_channels``
          before entering AFEM.
    """

    def __init__(
        self,
        num_classes: int = 6,
        backbone_pretrained: bool = True,
        afem_levels: int = 200,
        tapp_levels: int = 200,
        tapp_out_channels: int = 256,
        use_aux: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.use_aux = use_aux
        self.tapp_out_channels = tapp_out_channels

        self.backbone = _DilatedResNet101Backbone(backbone_pretrained=backbone_pretrained)

        self.shallow_proj_c2 = ConvBNReLU(256, tapp_out_channels, kernel_size=1, stride=1, padding=0)
        self.shallow_proj_c3 = ConvBNReLU(512, tapp_out_channels, kernel_size=1, stride=1, padding=0)
        self.shallow_proj_c4 = ConvBNReLU(1024, tapp_out_channels, kernel_size=1, stride=1, padding=0)
        self.shallow_fuse = ConvBNReLU(
            tapp_out_channels * 3,
            tapp_out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.afem = AFEM(
            in_channels=tapp_out_channels,
            num_levels=afem_levels,
            reduction=16,
        )

        self.tapp = TAPP(
            in_channels=2048,
            out_channels=tapp_out_channels,
            num_levels=tapp_levels,
            dilations=(4, 6, 8),
        )

        self.fusion = ConvBNReLU(
            tapp_out_channels * 2,
            tapp_out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.classifier = nn.Conv2d(tapp_out_channels, num_classes, kernel_size=1)
        self.aux_head = _AuxHead(1024, num_classes)

    def forward(self, x: torch.Tensor):
        """Run the full TANet.

        Args:
            x: Tensor with shape [B, 3, H, W].

        Returns:
            Training mode with ``use_aux=True``:
                (main_logits, aux_logits), each [B, num_classes, H, W]
            Other cases:
                main_logits [B, num_classes, H, W]
        """
        input_size = x.shape[-2:]

        # Backbone outputs:
        # c2: [B,  256, H/4, W/4]
        # c3: [B,  512, H/8, W/8]
        # c4: [B, 1024, H/8, W/8]
        # c5: [B, 2048, H/8, W/8]
        c2, c3, c4, c5 = self.backbone(x)
        target_size = c5.shape[-2:]

        # Shallow branch:
        # project each stage -> align to 1/8 -> concatenate -> fuse -> AFEM
        shallow_c2 = self.shallow_proj_c2(c2)
        shallow_c2 = F.interpolate(shallow_c2, size=target_size, mode="bilinear", align_corners=False)

        shallow_c3 = self.shallow_proj_c3(c3)
        shallow_c4 = self.shallow_proj_c4(c4)

        shallow = torch.cat([shallow_c2, shallow_c3, shallow_c4], dim=1)
        shallow = self.shallow_fuse(shallow)
        shallow = self.afem(shallow)

        # Deep branch:
        # c5 [B, 2048, H/8, W/8] -> TAPP [B, 256, H/8, W/8]
        deep = self.tapp(c5)

        # Final fusion head:
        # concat shallow/deep -> predict -> upsample back to input resolution
        fused = self.fusion(torch.cat([shallow, deep], dim=1))
        main_logits = self.classifier(fused)
        main_logits = F.interpolate(main_logits, size=input_size, mode="bilinear", align_corners=False)

        if self.use_aux and self.training:
            aux_logits = self.aux_head(c4, input_size)
            return main_logits, aux_logits

        return main_logits


__all__ = [
    "ThresholdAttentionMechanism",
    "AFEM",
    "TAPP",
    "TANet",
]
