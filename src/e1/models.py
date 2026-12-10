"""Quantization-ready ResNet-18 / MobileNetV2 adapted to 32x32 CIFAR-10 inputs.

We use torchvision's *quantizable* model definitions (QuantStub/DeQuantStub,
FloatFunctional for residual adds, fuse_model()) so the same graph can be
trained in FP32, post-training-quantized, or QAT-fine-tuned in eager mode.
"""
import torch.nn as nn
from torchvision.models.quantization import mobilenet_v2, resnet18


def build_model(arch: str, num_classes: int = 10) -> nn.Module:
    if arch == "resnet18":
        m = resnet18(weights=None, quantize=False, num_classes=num_classes)
        # CIFAR stem: 3x3 stride-1 conv, no max-pool (standard CIFAR ResNet adaptation)
        m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()
    elif arch == "mobilenet_v2":
        m = mobilenet_v2(weights=None, quantize=False, num_classes=num_classes)
        # CIFAR adaptation: remove two early down-samplings (32x32 -> 4x4 final map)
        m.features[0][0].stride = (1, 1)
        m.features[2].conv[1][0].stride = (1, 1)
    else:
        raise ValueError(f"unknown arch {arch}")
    return m
