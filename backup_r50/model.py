import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

import config


# ============================================================
# 1. U-NET RESNET34 KUSTOM (arsitektur asli Anda; MODEL_ARCH = "unet_resnet34")
# ============================================================

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = F.interpolate(
            x, size=skip.shape[-2:],
            mode="bilinear", align_corners=False
        )
        return self.conv(torch.cat([x, skip], dim=1))


class UNetResNet34(nn.Module):
    """
    U-Net dengan encoder ResNet34.

    pretrained:
      None  -> ikuti config.ENCODER_WEIGHTS ("imagenet" = bobot pretrained,
               selain itu dilatih dari awal)
      True  -> paksa bobot ImageNet
      False -> paksa dari awal (dipakai saat memuat checkpoint sendiri,
               agar tidak mengunduh bobot ImageNet yang akan ditimpa)
    """

    def __init__(self, num_classes=2, pretrained=None):
        super().__init__()

        if pretrained is None:
            pretrained = (
                str(getattr(config, "ENCODER_WEIGHTS", None)).lower() == "imagenet"
            )

        weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet34(weights=weights)

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.center = ConvBlock(512, 256)
        self.decoder4 = DecoderBlock(256, 256, 256)
        self.decoder3 = DecoderBlock(256, 128, 128)
        self.decoder2 = DecoderBlock(128, 64, 64)
        self.decoder1 = DecoderBlock(64, 64, 64)
        self.final_conv_block = ConvBlock(64, 32)
        self.classifier = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x):
        input_size = x.shape[-2:]
        x0 = self.relu(self.bn1(self.conv1(x)))  # H/2
        x1 = self.layer1(self.maxpool(x0))       # H/4
        x2 = self.layer2(x1)                     # H/8
        x3 = self.layer3(x2)                     # H/16
        x4 = self.layer4(x3)                     # H/32

        x = self.center(x4)
        x = self.decoder4(x, x3)
        x = self.decoder3(x, x2)
        x = self.decoder2(x, x1)
        x = self.decoder1(x, x0)
        x = F.interpolate(
            x, size=input_size,
            mode="bilinear", align_corners=False
        )
        x = self.final_conv_block(x)
        return self.classifier(x)


# ============================================================
# 2. U-NET RESNET50 KUSTOM + MODIFIKASI  (MODEL_ARCH = "unet_r50_custom")
#
# Tiap modifikasi punya saklar (lihat config.py, ABLATION A-E):
#   use_attention_gate : Attention Gate pada setiap skip connection
#   use_aspp           : ASPP (konteks multi-skala) di bottleneck
#   use_boundary_head  : cabang batas bangunan (loss tambahan di train.py),
#                        fitur batas juga digabung ke klasifikasi akhir
#   use_mixstyle       : MixStyle di lapisan awal encoder (ketahanan domain)
# ============================================================

class MixStyle(nn.Module):
    """
    MixStyle (Zhou dkk., ICLR 2021): mencampur statistik fitur (mean dan std
    per kanal) antar-sampel dalam batch pada lapisan awal. Hanya aktif saat
    training. Membuat model kurang peka terhadap gaya (warna, kontras, tekstur),
    sehingga lebih tahan terhadap perbedaan domain.
    """

    def __init__(self, p=0.5, alpha=0.1, eps=1e-6):
        super().__init__()
        self.p = float(p)
        self.alpha = float(alpha)
        self.eps = float(eps)

    def forward(self, x):

        if not self.training or x.size(0) < 2:
            return x

        if random.random() > self.p:
            return x

        batch = x.size(0)

        mean = x.mean(dim=(2, 3), keepdim=True)
        var = ((x - mean) ** 2).mean(dim=(2, 3), keepdim=True)
        std = (var + self.eps).sqrt()

        mean = mean.detach()
        std = std.detach()

        normalized = (x - mean) / std

        lam = torch.distributions.Beta(self.alpha, self.alpha).sample(
            (batch, 1, 1, 1)
        ).to(device=x.device, dtype=x.dtype)

        permutation = torch.randperm(batch, device=x.device)

        mixed_mean = mean * lam + mean[permutation] * (1.0 - lam)
        mixed_std = std * lam + std[permutation] * (1.0 - lam)

        return normalized * mixed_std + mixed_mean


class ASPP(nn.Module):
    """
    Atrous Spatial Pyramid Pooling. Bottleneck ResNet berada di stride 32,
    jadi rate dilasi dibuat setengah dari DeepLab stride 16: (3, 6, 9).
    Cabang global pooling tanpa BatchNorm agar aman untuk batch kecil.
    """

    def __init__(self, in_channels=2048, out_channels=256, rates=(3, 6, 9)):
        super().__init__()

        def conv_branch(kernel, dilation):

            padding = 0 if kernel == 1 else dilation

            return nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size=kernel, padding=padding,
                    dilation=dilation, bias=False
                ),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )

        self.branches = nn.ModuleList(
            [conv_branch(1, 1)] + [conv_branch(3, int(r)) for r in rates]
        )

        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

        self.project = nn.Sequential(
            nn.Conv2d(
                out_channels * (len(rates) + 2), out_channels,
                kernel_size=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
        )

    def forward(self, x):

        size = x.shape[-2:]

        features = [branch(x) for branch in self.branches]

        pooled = F.interpolate(
            self.global_pool(x), size=size,
            mode="bilinear", align_corners=False
        )

        features.append(pooled)

        return self.project(torch.cat(features, dim=1))


class AttentionGate(nn.Module):
    """Attention Gate (Attention U-Net): menyaring fitur skip memakai fitur decoder."""

    def __init__(self, skip_channels, gate_channels, inter_channels):
        super().__init__()

        self.skip_conv = nn.Sequential(
            nn.Conv2d(skip_channels, inter_channels, 1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )

        self.gate_conv = nn.Sequential(
            nn.Conv2d(gate_channels, inter_channels, 1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )

        self.attention = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, skip, gate):

        gate = F.interpolate(
            gate, size=skip.shape[-2:],
            mode="bilinear", align_corners=False
        )

        alpha = self.attention(self.skip_conv(skip) + self.gate_conv(gate))

        return skip * alpha


class GatedDecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, use_attention):
        super().__init__()

        self.attention = (
            AttentionGate(
                skip_channels, in_channels,
                max(16, min(skip_channels, in_channels) // 2)
            )
            if use_attention else None
        )

        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x, skip):

        x = F.interpolate(
            x, size=skip.shape[-2:],
            mode="bilinear", align_corners=False
        )

        if self.attention is not None:
            skip = self.attention(skip, x)

        return self.conv(torch.cat([x, skip], dim=1))


class MultiScaleFeatureAggregation(nn.Module):
    """Project four decoder scales, align to D1, concatenate and fuse."""
    def __init__(self, channels=(256, 128, 64, 64), width=32):
        super().__init__()
        self.projections = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c, width, 1, bias=False),
                          nn.BatchNorm2d(width), nn.ReLU(inplace=True))
            for c in channels
        ])
        self.fuse = nn.Sequential(
            nn.Conv2d(width * len(channels), 64, 1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True)
        )

    def forward(self, features):
        size = features[-1].shape[-2:]
        aligned = []
        for feature, project in zip(features, self.projections):
            x = project(feature)
            if x.shape[-2:] != size:
                x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
            aligned.append(x)
        return self.fuse(torch.cat(aligned, dim=1))


class UNetR50Custom(nn.Module):
    """
    U-Net dengan encoder ResNet50 (torchvision) dan modifikasi opsional.
    Keluaran forward: logits segmentasi [B, num_classes, H, W].
    Jika use_boundary_head dan mode training, logits batas [B, 1, H, W]
    tersedia di atribut `aux_boundary` (dipakai train.py untuk loss tambahan).
    """

    def __init__(
        self,
        num_classes=2,
        pretrained=None,
        use_attention_gate=False,
        use_aspp=False,
        use_boundary_head=False,
        use_mixstyle=False,
        mixstyle_p=0.5,
        mixstyle_alpha=0.1,
        aspp_rates=(3, 6, 9),
        use_msfa=False,
    ):
        super().__init__()

        if pretrained is None:
            pretrained = (
                str(getattr(config, "ENCODER_WEIGHTS", None)).lower() == "imagenet"
            )

        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet50(weights=weights)

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1   # 256 kanal, H/4
        self.layer2 = backbone.layer2   # 512 kanal, H/8
        self.layer3 = backbone.layer3   # 1024 kanal, H/16
        self.layer4 = backbone.layer4   # 2048 kanal, H/32

        self.use_boundary_head = bool(use_boundary_head)

        self.mixstyle = (
            MixStyle(mixstyle_p, mixstyle_alpha)
            if use_mixstyle else nn.Identity()
        )

        self.center = (
            ASPP(2048, 256, rates=aspp_rates)
            if use_aspp else ConvBlock(2048, 256)
        )

        self.decoder4 = GatedDecoderBlock(256, 1024, 256, use_attention_gate)
        self.decoder3 = GatedDecoderBlock(256, 512, 128, use_attention_gate)
        self.decoder2 = GatedDecoderBlock(128, 256, 64, use_attention_gate)
        self.decoder1 = GatedDecoderBlock(64, 64, 64, use_attention_gate)

        self.msfa = MultiScaleFeatureAggregation() if use_msfa else None
        self.final_conv_block = ConvBlock(64, 32)

        if self.use_boundary_head:
            self.boundary_block = ConvBlock(32, 16)
            self.boundary_out = nn.Conv2d(16, 1, kernel_size=1)
            self.classifier = nn.Conv2d(32 + 16, num_classes, kernel_size=1)
        else:
            self.classifier = nn.Conv2d(32, num_classes, kernel_size=1)

        self.aux_boundary = None

    def forward(self, x):

        input_size = x.shape[-2:]

        x0 = self.relu(self.bn1(self.conv1(x)))          # H/2, 64
        x1 = self.mixstyle(self.layer1(self.maxpool(x0)))  # H/4, 256
        x2 = self.mixstyle(self.layer2(x1))                # H/8, 512
        x3 = self.layer3(x2)                               # H/16, 1024
        x4 = self.layer4(x3)                               # H/32, 2048

        x = self.center(x4)
        d4 = self.decoder4(x, x3)
        d3 = self.decoder3(d4, x2)
        d2 = self.decoder2(d3, x1)
        d1 = self.decoder1(d2, x0)
        x = self.msfa((d4, d3, d2, d1)) if self.msfa is not None else d1

        x = F.interpolate(
            x, size=input_size,
            mode="bilinear", align_corners=False
        )

        features = self.final_conv_block(x)

        if self.use_boundary_head:

            boundary_features = self.boundary_block(features)
            boundary_logits = self.boundary_out(boundary_features)

            # Disimpan hanya saat training; saat evaluasi dibuang agar hemat memori.
            self.aux_boundary = boundary_logits if self.training else None

            features = torch.cat([features, boundary_features], dim=1)

        else:

            self.aux_boundary = None

        return self.classifier(features)


def masks_to_boundary(masks, width=2):
    """
    Mask bangunan [B,H,W] (0/1) -> peta batas [B,1,H,W] (0/1).
    Batas = selisih dilasi dan erosi, ketebalan sekitar `width` piksel
    di tiap sisi tepi bangunan.
    """
    m = (masks == 1).float().unsqueeze(1)

    kernel = 2 * int(width) + 1

    dilated = F.max_pool2d(m, kernel, stride=1, padding=int(width))
    eroded = -F.max_pool2d(-m, kernel, stride=1, padding=int(width))

    return (dilated - eroded).clamp(0, 1)


def model_options_from_config():
    """Opsi model kustom dari config.py (disimpan juga di checkpoint)."""
    return {
        "use_msfa": bool(getattr(config, "USE_MSFA", False)),
        "use_attention_gate": bool(getattr(config, "USE_ATTENTION_GATE", False)),
        "use_aspp": bool(getattr(config, "USE_ASPP", False)),
        "use_boundary_head": bool(getattr(config, "USE_BOUNDARY_HEAD", False)),
        "use_mixstyle": bool(getattr(config, "USE_MIXSTYLE", False)),
        "mixstyle_p": float(getattr(config, "MIXSTYLE_P", 0.5)),
        "mixstyle_alpha": float(getattr(config, "MIXSTYLE_ALPHA", 0.1)),
        "aspp_rates": list(getattr(config, "ASPP_RATES", (3, 6, 9))),
    }


# ============================================================
# 3. MODEL DARI segmentation_models_pytorch (smp)
# ============================================================

# Nama pendek -> (decoder smp, encoder smp)
_SMP_PRESETS = {
    "unet_resnet50": ("Unet", "resnet50"),
    "unet_resnet101": ("Unet", "resnet101"),
    "unetpp_resnet34": ("UnetPlusPlus", "resnet34"),
    "unetpp_resnet50": ("UnetPlusPlus", "resnet50"),
    "unetpp_resnet101": ("UnetPlusPlus", "resnet101"),
    "deeplabv3plus_resnet50": ("DeepLabV3Plus", "resnet50"),
    "deeplabv3plus_resnet101": ("DeepLabV3Plus", "resnet101"),
    "segformer_b2": ("Segformer", "mit_b2"),
    "segformer_b3": ("Segformer", "mit_b3"),
}


def parse_arch(arch):
    """
    Return None untuk U-Net ResNet34 kustom, atau (decoder, encoder) untuk smp.
    Selain preset, bisa memakai format bebas: "smp:<Decoder>:<encoder>",
    mis. "smp:Unet:efficientnet-b4" atau "smp:UnetPlusPlus:tu-convnext_tiny".
    (Model "unet_r50_custom" ditangani langsung oleh build_model.)
    """
    arch = str(arch).strip()

    if arch == "unet_resnet34":
        return None

    if arch in _SMP_PRESETS:
        return _SMP_PRESETS[arch]

    if arch.lower().startswith("smp:"):
        parts = arch.split(":", 2)
        if len(parts) == 3 and parts[1] and parts[2]:
            return parts[1], parts[2]

    raise ValueError(
        f"MODEL_ARCH tidak dikenal: '{arch}'. Pilihan: unet_resnet34, "
        f"unet_r50_custom, {', '.join(_SMP_PRESETS)}, atau 'smp:<Decoder>:<encoder>'."
    )


class SMPSegmentationModel(nn.Module):
    """Pembungkus smp agar keluaran sama: logits [B, num_classes, H, W]."""

    def __init__(self, decoder, encoder, num_classes=2, pretrained=False):
        super().__init__()

        try:
            import segmentation_models_pytorch as smp
        except ImportError as error:
            raise ImportError(
                "Arsitektur ini membutuhkan segmentation_models_pytorch: "
                "pip install segmentation-models-pytorch"
            ) from error

        if not hasattr(smp, decoder):
            raise ValueError(
                f"Versi segmentation_models_pytorch Anda tidak punya '{decoder}'. "
                "Coba: pip install -U segmentation-models-pytorch"
            )

        self.net = getattr(smp, decoder)(
            encoder_name=encoder,
            encoder_weights="imagenet" if pretrained else None,
            in_channels=3,
            classes=num_classes,
            activation=None
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# 4. FACTORY
# ============================================================

def build_model(num_classes=2, pretrained=None, arch=None, options=None):
    """
    arch:       None -> config.MODEL_ARCH
    pretrained: None -> config.ENCODER_WEIGHTS == "imagenet"
                False -> tidak mengunduh bobot (untuk memuat checkpoint)
    options:    hanya untuk "unet_r50_custom". None -> dari config.py;
                evaluate.py mengisinya dari checkpoint agar arsitekturnya sama.
    """
    arch = arch or getattr(config, "MODEL_ARCH", "unet_resnet34")

    if pretrained is None:
        pretrained = (
            str(getattr(config, "ENCODER_WEIGHTS", None)).lower() == "imagenet"
        )

    if str(arch).strip() == "unet_r50_custom":

        opts = dict(options) if options else model_options_from_config()

        return UNetR50Custom(
            num_classes=num_classes,
            pretrained=pretrained,
            **opts
        )

    spec = parse_arch(arch)

    if spec is None:
        return UNetResNet34(num_classes=num_classes, pretrained=pretrained)

    decoder, encoder = spec

    return SMPSegmentationModel(
        decoder, encoder,
        num_classes=num_classes,
        pretrained=pretrained
    )
