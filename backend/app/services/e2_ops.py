"""TorchVision replacements for the small subset of MMCV used in HQ inference."""

from torch import nn
from torchvision.ops import deform_conv2d


class ConvModule(nn.Module):
    def __init__(self, norm_cfg, act_cfg, **kwargs):
        super().__init__()
        if norm_cfg is not None or (act_cfg and act_cfg["type"] != "ReLU"):
            raise ValueError("Unexpected SPyNet layer")
        self.conv = nn.Conv2d(**kwargs)
        self.activation = nn.ReLU() if act_cfg else nn.Identity()

    def forward(self, x):
        return self.activation(self.conv(x))


class ModulatedDeformConv2d(nn.Conv2d):
    def __init__(self, *args, deform_groups, **kwargs):
        super().__init__(*args, **kwargs)
        self.deform_groups = deform_groups


def constant_init(layer, val, bias):
    nn.init.constant_(layer.weight, val)
    nn.init.constant_(layer.bias, bias)


def modulated_deform_conv2d(
    x, offset, mask, weight, bias, stride, padding, dilation, groups, deform_groups
):
    # TorchVision infers both group counts from the tensor dimensions.
    if (
        offset.shape[1] != 2 * deform_groups * weight.shape[2] * weight.shape[3]
        or x.shape[1] != groups * weight.shape[1]
    ):
        raise ValueError("Unexpected deformable convolution groups")
    return deform_conv2d(x, offset, weight, bias, stride, padding, dilation, mask)
