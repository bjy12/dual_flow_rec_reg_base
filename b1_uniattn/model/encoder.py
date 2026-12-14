from copy import deepcopy

from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50

from .position import upsampling_grid


def aligned_up(features, grid):
    return F.grid_sample(features, grid.expand(len(features), -1, -1, -1),
                         padding_mode='border', align_corners=False)


def neck_layer(inputs, outputs, kernel):
    conv = nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2, bias=False)
    nn.init.kaiming_normal_(conv.weight, mode='fan_out', nonlinearity='relu')
    return nn.Sequential(conv, nn.GroupNorm(32, outputs))


class FPNDRREncoder(nn.Module):
    def __init__(self, out_channels=128):
        super().__init__()
        net = resnet50(weights=None, norm_layer=lambda channels: nn.GroupNorm(32, channels))
        conv = net.conv1
        net.conv1 = nn.Conv2d(1, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=False)
        nn.init.kaiming_normal_(net.conv1.weight, mode="fan_out", nonlinearity="relu")
        self.backbone = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2)
        self.lat1 = neck_layer(256, out_channels, 1)
        self.lat2 = neck_layer(512, out_channels, 1)
        self.smooth = neck_layer(out_channels, out_channels, 3)
        self.register_buffer('up_grid', upsampling_grid(), persistent=False)

    def copy_through_layer1(self):
        """Copy only the stem and first ResNet stage, without consuming RNG."""
        expected = (nn.Conv2d, nn.GroupNorm, nn.ReLU, nn.MaxPool2d, nn.Sequential, nn.Sequential)
        if len(self.backbone) != len(expected) or not all(
                isinstance(m, t) for m, t in zip(self.backbone, expected)):
            raise ValueError('Unexpected ResNet stage layout for split_layer1')
        return deepcopy(self.backbone[:5])

    def forward_from_c1(self, c1):
        low = self.lat1(c1)
        high = aligned_up(self.lat2(self.backbone[5](c1)), self.up_grid)
        return F.gelu(self.smooth(F.gelu(low + high)))

    def forward(self, images):
        return self.forward_from_c1(self.backbone[:5](images))
