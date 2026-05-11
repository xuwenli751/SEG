from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Conv2d, Module, Parameter
from torchvision import models


def _resolve_resnet34_weights(backbone_pretrained: bool):
    if not backbone_pretrained:
        return None
    try:
        return models.ResNet34_Weights.IMAGENET1K_V1
    except AttributeError:
        return True


def l2_norm(x, eps=1e-6):
    x = x.float()
    norm = torch.norm(x, p=2, dim=-2).clamp_min(eps)
    return torch.einsum("bcn, bn->bcn", x, 1.0 / norm)


class ConvBnRelu(nn.Module):
    def __init__(
        self,
        in_planes,
        out_planes,
        ksize,
        stride,
        pad,
        dilation=1,
        groups=1,
        has_bn=True,
        norm_layer=nn.BatchNorm2d,
        bn_eps=1e-5,
        has_relu=True,
        inplace=True,
        has_bias=False,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=ksize,
            stride=stride,
            padding=pad,
            dilation=dilation,
            groups=groups,
            bias=has_bias,
        )
        self.has_bn = has_bn
        if self.has_bn:
            self.bn = norm_layer(out_planes, eps=bn_eps)
        self.has_relu = has_relu
        if self.has_relu:
            self.relu = nn.ReLU(inplace=inplace)

    def forward(self, x):
        x = self.conv(x)
        if self.has_bn:
            x = self.bn(x)
        if self.has_relu:
            x = self.relu(x)
        return x


class Attention(Module):
    def __init__(self, in_places, scale=8, eps=1e-6):
        super().__init__()
        self.gamma = Parameter(torch.zeros(1))
        self.in_places = in_places
        self.l2_norm = l2_norm
        self.eps = eps

        self.query_conv = Conv2d(in_channels=in_places, out_channels=in_places // scale, kernel_size=1)
        self.key_conv = Conv2d(in_channels=in_places, out_channels=in_places // scale, kernel_size=1)
        self.value_conv = Conv2d(in_channels=in_places, out_channels=in_places, kernel_size=1)

    def forward(self, x):
        batch_size, channels, height, width = x.shape
        autocast_ctx = torch.cuda.amp.autocast(enabled=False) if x.is_cuda else nullcontext()
        with autocast_ctx:
            x_float = x.float()
            query = self.query_conv(x_float).view(batch_size, -1, height * width)
            key = self.key_conv(x_float).view(batch_size, -1, height * width)
            value = self.value_conv(x_float).view(batch_size, -1, height * width)

            query = self.l2_norm(query, eps=self.eps).permute(-3, -1, -2)
            key = self.l2_norm(key, eps=self.eps)

            denom = height * width + torch.einsum("bnc, bc->bn", query, torch.sum(key, dim=-1) + self.eps)
            denom = denom.clamp_min(self.eps)
            tailor_sum = 1.0 / denom
            value_sum = torch.einsum("bcn->bc", value).unsqueeze(-1)
            value_sum = value_sum.expand(-1, channels, height * width)

            matrix = torch.einsum("bmn, bcn->bmc", key, value)
            matrix_sum = value_sum + torch.einsum("bnm, bmc->bcn", query, matrix)

            weight_value = torch.einsum("bcn, bn->bcn", matrix_sum, tailor_sum)
            weight_value = weight_value.view(batch_size, channels, height, width)
            output = self.gamma.float() * weight_value

        return output.to(dtype=x.dtype).contiguous()


class AttentionAggregationModule(nn.Module):
    def __init__(self, in_chan, out_chan):
        super().__init__()
        self.convblk = ConvBnRelu(in_chan, out_chan, ksize=1, stride=1, pad=0)
        self.conv_atten = Attention(out_chan)

    def forward(self, s5, s4, s3, s2):
        fcat = torch.cat([s5, s4, s3, s2], dim=1)
        feat = self.convblk(fcat)
        atten = self.conv_atten(feat)
        return atten + feat


class Conv3x3GNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, upsample=False):
        super().__init__()
        self.upsample = upsample
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(32, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.block(x)
        if self.upsample:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True)
        return x


class FPNBlock(nn.Module):
    def __init__(self, pyramid_channels, skip_channels):
        super().__init__()
        self.skip_conv = nn.Conv2d(skip_channels, pyramid_channels, kernel_size=1)

    def forward(self, x):
        x, skip = x
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        skip = self.skip_conv(skip)
        return x + skip


class SegmentationBlock(nn.Module):
    def __init__(self, in_channels, out_channels, n_upsamples=0):
        super().__init__()
        blocks = [Conv3x3GNReLU(in_channels, out_channels, upsample=bool(n_upsamples))]
        if n_upsamples > 1:
            for _ in range(1, n_upsamples):
                blocks.append(Conv3x3GNReLU(out_channels, out_channels, upsample=True))
        self.block = nn.Sequential(*blocks)

    def forward(self, x):
        return self.block(x)


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden_channels = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=False),
        )

    def forward(self, x):
        avg_out = self.mlp(F.adaptive_avg_pool2d(x, output_size=1))
        max_out = self.mlp(F.adaptive_max_pool2d(x, output_size=1))
        return torch.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return torch.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, spatial_kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction=reduction)
        self.spatial_attention = SpatialAttention(kernel_size=spatial_kernel_size)

    def forward(self, x):
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x


class BGADRBranch(nn.Module):
    def __init__(
        self,
        c2_channels=64,
        c3_channels=128,
        c4_channels=256,
        out_channels=64,
        dropout=0.1,
        cbam_reduction=16,
        attention_type="cbam",
        detail_inputs=("c2", "c3"),
        detail_target="c2",
    ):
        super().__init__()
        if attention_type not in {"cbam", "none"}:
            raise ValueError(f"Unsupported BGADR attention_type: {attention_type}")
        detail_inputs = tuple(detail_inputs)
        supported_inputs = {"c2", "c3", "c4"}
        if not detail_inputs or any(name not in supported_inputs for name in detail_inputs):
            raise ValueError(f"Unsupported BGADR detail_inputs: {detail_inputs}")
        if detail_target not in supported_inputs:
            raise ValueError(f"Unsupported BGADR detail_target: {detail_target}")
        self.attention_type = attention_type
        self.detail_inputs = detail_inputs
        self.detail_target = detail_target
        self.c2_project = ConvBnRelu(c2_channels, out_channels, ksize=1, stride=1, pad=0)
        self.c3_project = ConvBnRelu(c3_channels, out_channels, ksize=1, stride=1, pad=0)
        self.c4_project = ConvBnRelu(c4_channels, out_channels, ksize=1, stride=1, pad=0)
        self.fuse = nn.Sequential(
            ConvBnRelu(out_channels * len(detail_inputs), out_channels, ksize=3, stride=1, pad=1),
            ConvBnRelu(out_channels, out_channels, ksize=3, stride=1, pad=1, has_relu=False),
        )
        self.cbam = CBAM(out_channels, reduction=cbam_reduction) if attention_type == "cbam" else nn.Identity()
        self.build_head = nn.Sequential(
            ConvBnRelu(out_channels, out_channels, ksize=3, stride=1, pad=1),
            nn.Dropout2d(p=dropout, inplace=False),
            nn.Conv2d(out_channels, 1, kernel_size=1),
        )
        self.edge_head = nn.Sequential(
            ConvBnRelu(out_channels, out_channels, ksize=3, stride=1, pad=1),
            nn.Dropout2d(p=dropout, inplace=False),
            nn.Conv2d(out_channels, 1, kernel_size=1),
        )

    def forward(self, c2, c3, c4, gamma_att, gamma_edge=None, gamma_build=None):
        target_sizes = {
            "c2": c2.shape[-2:],
            "c3": c3.shape[-2:],
            "c4": c4.shape[-2:],
        }
        target_size = target_sizes[self.detail_target]
        projected_features = {
            "c2": F.interpolate(
                self.c2_project(c2),
                size=target_size,
                mode="bilinear",
                align_corners=False,
            ),
            "c3": F.interpolate(
                self.c3_project(c3),
                size=target_size,
                mode="bilinear",
                align_corners=False,
            ),
            "c4": F.interpolate(
                self.c4_project(c4),
                size=target_size,
                mode="bilinear",
                align_corners=False,
            ),
        }
        detail = self.fuse(torch.cat([projected_features[name] for name in self.detail_inputs], dim=1))
        if self.attention_type == "cbam":
            detail_refined = detail + gamma_att * self.cbam(detail)
        else:
            detail_refined = detail
        build_logits = self.build_head(detail_refined)
        edge_logits = self.edge_head(detail_refined)
        guidance = 1.0
        if gamma_edge is not None:
            edge_prob = torch.sigmoid(edge_logits)
            guidance = guidance + gamma_edge * edge_prob
        if gamma_build is not None:
            build_prob = torch.sigmoid(build_logits)
            guidance = guidance + gamma_build * build_prob
        detail_guided = detail_refined * guidance
        return detail_guided, build_logits, edge_logits


class A2FPN(nn.Module):
    def __init__(
        self,
        band=3,
        class_num=6,
        encoder_channels=(512, 256, 128, 64),
        pyramid_channels=64,
        segmentation_channels=64,
        dropout=0.2,
        building_class_index=1,
        building_dropout=0.1,
        use_building_logit_correction=False,
        use_edge_detail_guidance=True,
        use_building_detail_guidance=False,
        attention_type="cbam",
        detail_inputs=("c2", "c3"),
        detail_target="c2",
        detail_injection_target="p2",
        cbam_reduction=16,
        backbone_pretrained=True,
    ):
        super().__init__()
        self.name = "A2FPN_BGADR_R34"
        self.building_class_index = building_class_index
        self.use_building_logit_correction = use_building_logit_correction
        self.use_edge_detail_guidance = use_edge_detail_guidance
        self.use_building_detail_guidance = use_building_detail_guidance
        if detail_injection_target not in {"p2", "p3"}:
            raise ValueError(f"Unsupported detail_injection_target: {detail_injection_target}")
        self.detail_injection_target = detail_injection_target

        weights = _resolve_resnet34_weights(backbone_pretrained)
        try:
            self.base_model = models.resnet34(weights=weights)
        except TypeError:
            self.base_model = models.resnet34(pretrained=bool(weights))

        self.base_layers = list(self.base_model.children())
        self.layer_down0 = nn.Sequential(*self.base_layers[:3])
        self.layer_down1 = nn.Sequential(*self.base_layers[3:5])
        self.layer_down2 = self.base_layers[5]
        self.layer_down3 = self.base_layers[6]
        self.layer_down4 = self.base_layers[7]

        self.bgadr_branch = BGADRBranch(
            c2_channels=encoder_channels[3],
            c3_channels=encoder_channels[2],
            c4_channels=encoder_channels[1],
            out_channels=pyramid_channels,
            dropout=building_dropout,
            cbam_reduction=cbam_reduction,
            attention_type=attention_type,
            detail_inputs=detail_inputs,
            detail_target=detail_target,
        )
        self.alpha = nn.Parameter(torch.tensor(0.0))
        self.gamma_att = nn.Parameter(torch.tensor(0.0))
        self.gamma_edge = nn.Parameter(torch.tensor(0.0))
        if self.use_building_detail_guidance:
            self.gamma_build = nn.Parameter(torch.tensor(0.0))
        self.build_beta = nn.Parameter(torch.tensor(0.0))

        self.conv1 = nn.Conv2d(encoder_channels[0], pyramid_channels, kernel_size=1)
        self.p4 = FPNBlock(pyramid_channels, encoder_channels[1])
        self.p3 = FPNBlock(pyramid_channels, encoder_channels[2])
        self.p2 = FPNBlock(pyramid_channels, encoder_channels[3])

        self.s5 = SegmentationBlock(pyramid_channels, segmentation_channels, n_upsamples=3)
        self.s4 = SegmentationBlock(pyramid_channels, segmentation_channels, n_upsamples=2)
        self.s3 = SegmentationBlock(pyramid_channels, segmentation_channels, n_upsamples=1)
        self.s2 = SegmentationBlock(pyramid_channels, segmentation_channels, n_upsamples=0)

        feat_channels = segmentation_channels * 4
        self.attention = AttentionAggregationModule(feat_channels, feat_channels)
        self.final_conv = nn.Conv2d(feat_channels, class_num, kernel_size=1, padding=0)
        self.dropout = nn.Dropout2d(p=dropout, inplace=True)

    def _decode(self, x):
        input_hw = x.shape[-2:]

        c1 = self.layer_down0(x)
        c2 = self.layer_down1(c1)
        c3 = self.layer_down2(c2)
        c4 = self.layer_down3(c3)
        c5 = self.layer_down4(c4)

        detail_guided, build_logits, edge_logits = self.bgadr_branch(
            c2,
            c3,
            c4,
            gamma_att=self.gamma_att,
            gamma_edge=self.gamma_edge if self.use_edge_detail_guidance else None,
            gamma_build=self.gamma_build if self.use_building_detail_guidance else None,
        )

        p5 = self.conv1(c5)
        p4 = self.p4([p5, c4])
        p3 = self.p3([p4, c3])
        p2_original = self.p2([p3, c2])
        if self.detail_injection_target == "p3":
            p3 = p3 + self.alpha * detail_guided
            p2 = self.p2([p3, c2])
        else:
            p2 = p2_original + self.alpha * detail_guided

        s5 = self.s5(p5)
        s4 = self.s4(p4)
        s3 = self.s3(p3)
        s2 = self.s2(p2)

        feat = self.dropout(self.attention(s5, s4, s3, s2))
        seg_logits = self.final_conv(feat)
        seg_logits = F.interpolate(seg_logits, size=input_hw, mode="bilinear", align_corners=True)

        build_logits = F.interpolate(build_logits, size=input_hw, mode="bilinear", align_corners=True)
        edge_logits = F.interpolate(edge_logits, size=input_hw, mode="bilinear", align_corners=True)
        return seg_logits, build_logits, edge_logits

    def forward(self, x, return_aux=False, return_build_aux=False):
        seg_logits, build_logits, edge_logits = self._decode(x)

        if self.use_building_logit_correction:
            building_slice = seg_logits[:, self.building_class_index : self.building_class_index + 1]
            building_slice = building_slice + self.build_beta * build_logits
            seg_logits = torch.cat(
                [
                    seg_logits[:, : self.building_class_index],
                    building_slice,
                    seg_logits[:, self.building_class_index + 1 :],
                ],
                dim=1,
            )

        if return_aux:
            return seg_logits, {"build_logits": build_logits, "edge_logits": edge_logits}
        if return_build_aux:
            return seg_logits, build_logits
        return seg_logits


if __name__ == "__main__":
    model = A2FPN(backbone_pretrained=False).cuda()
    sample = torch.rand(2, 3, 512, 512).cuda()
    output = model(sample)
    aux_output, aux = model(sample, return_aux=True)
    print(output.shape)
    print(aux_output.shape)
    print(aux["build_logits"].shape)
    print(aux["edge_logits"].shape)
