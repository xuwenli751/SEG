import torch
import torch.nn as nn
import torch.nn.functional as F
from contextlib import nullcontext
from torchvision import models
from torch.nn import Module, Conv2d, Parameter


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
            q = self.query_conv(x_float).view(batch_size, -1, height * width)
            k = self.key_conv(x_float).view(batch_size, -1, height * width)
            v = self.value_conv(x_float).view(batch_size, -1, height * width)

            q = self.l2_norm(q, eps=self.eps).permute(-3, -1, -2)
            k = self.l2_norm(k, eps=self.eps)

            denom = height * width + torch.einsum("bnc, bc->bn", q, torch.sum(k, dim=-1) + self.eps)
            denom = denom.clamp_min(self.eps)
            tailor_sum = 1.0 / denom
            value_sum = torch.einsum("bcn->bc", v).unsqueeze(-1)
            value_sum = value_sum.expand(-1, channels, height * width)

            matrix = torch.einsum("bmn, bcn->bmc", k, v)
            matrix_sum = value_sum + torch.einsum("bnm, bmc->bcn", q, matrix)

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
            nn.Conv2d(in_channels, out_channels, (3, 3), stride=1, padding=1, bias=False),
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


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class EdgeBranch(nn.Module):
    def __init__(self, in_channels=64, hidden_channels=32):
        super().__init__()
        self.proj = ConvBNReLU(in_channels, hidden_channels, kernel_size=1, stride=1, padding=0)
        self.conv1 = ConvBNReLU(hidden_channels, hidden_channels, kernel_size=3, stride=1, padding=1)
        self.conv2 = ConvBNReLU(hidden_channels, hidden_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = self.proj(x)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class BoundaryGuidedP2Fusion(nn.Module):
    def __init__(self, pyramid_channels=64, edge_channels=32, edge_proj_channels=16):
        super().__init__()
        self.edge_proj = ConvBNReLU(edge_channels, edge_proj_channels, kernel_size=1, stride=1, padding=0)
        fused_channels = pyramid_channels * 2 + edge_proj_channels
        self.fuse1 = ConvBNReLU(fused_channels, pyramid_channels, kernel_size=3, stride=1, padding=1)
        self.fuse2 = ConvBNReLU(pyramid_channels, pyramid_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, p3, p2_lat, e2_feat):
        p2_td = F.interpolate(p3, scale_factor=2, mode="nearest")
        e2_proj = self.edge_proj(e2_feat)
        p2_cat = torch.cat([p2_td, p2_lat, e2_proj], dim=1)
        p2 = self.fuse1(p2_cat)
        p2 = self.fuse2(p2)
        return p2


class A2FPN(nn.Module):
    def __init__(
        self,
        band=3,
        class_num=6,
        encoder_channels=(512, 256, 128, 64),
        pyramid_channels=64,
        segmentation_channels=64,
        dropout=0.2,
        use_edge_branch=False,
        use_p2_bgf=False,
        bgf_alpha=0.3,
    ):
        super().__init__()
        self.name = "A2FPN_BGF_R34"
        self.use_edge_branch = use_edge_branch
        self.use_p2_bgf = use_p2_bgf
        self.bgf_alpha = bgf_alpha
        self.base_model = models.resnet34(pretrained=True)
        self.base_layers = list(self.base_model.children())
        self.layer_down0 = nn.Sequential(*self.base_layers[:3])
        self.layer_down1 = nn.Sequential(*self.base_layers[3:5])
        self.layer_down2 = self.base_layers[5]
        self.layer_down3 = self.base_layers[6]
        self.layer_down4 = self.base_layers[7]

        self.conv1 = nn.Conv2d(encoder_channels[0], pyramid_channels, kernel_size=1)
        self.p4 = FPNBlock(pyramid_channels, encoder_channels[1])
        self.p3 = FPNBlock(pyramid_channels, encoder_channels[2])
        self.p2 = FPNBlock(pyramid_channels, encoder_channels[3])

        self.edge_branch = EdgeBranch(in_channels=encoder_channels[3], hidden_channels=32)
        self.p2_fusion = BoundaryGuidedP2Fusion(
            pyramid_channels=pyramid_channels,
            edge_channels=32,
            edge_proj_channels=16,
        )

        self.s5 = SegmentationBlock(pyramid_channels, segmentation_channels, n_upsamples=3)
        self.s4 = SegmentationBlock(pyramid_channels, segmentation_channels, n_upsamples=2)
        self.s3 = SegmentationBlock(pyramid_channels, segmentation_channels, n_upsamples=1)
        self.s2 = SegmentationBlock(pyramid_channels, segmentation_channels, n_upsamples=0)

        self.attention = AttentionAggregationModule(segmentation_channels * 4, segmentation_channels * 4)
        self.final_conv = nn.Conv2d(segmentation_channels * 4, class_num, kernel_size=1, padding=0)
        self.dropout = nn.Dropout2d(p=dropout, inplace=True)

    def forward(self, x):
        c1 = self.layer_down0(x)
        c2 = self.layer_down1(c1)
        c3 = self.layer_down2(c2)
        c4 = self.layer_down3(c3)
        c5 = self.layer_down4(c4)

        p5 = self.conv1(c5)
        p4 = self.p4([p5, c4])
        p3 = self.p3([p4, c3])
        p2_base = self.p2([p3, c2])

        p2 = p2_base
        if self.use_edge_branch:
            e2_feat = self.edge_branch(c2)
            if self.use_p2_bgf:
                p2_lat = self.p2.skip_conv(c2)
                p2_bgf = self.p2_fusion(p3, p2_lat, e2_feat)
                p2 = p2_base + self.bgf_alpha * p2_bgf

        s5 = self.s5(p5)
        s4 = self.s4(p4)
        s3 = self.s3(p3)
        s2 = self.s2(p2)

        out = self.dropout(self.attention(s5, s4, s3, s2))
        out = self.final_conv(out)
        out = F.interpolate(out, scale_factor=4, mode="bilinear", align_corners=True)
        return out
