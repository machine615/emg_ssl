"""
1D ResNet model for EMG gesture classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock1D(nn.Module):
    """Basic residual block for 1D ResNet"""
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None,
                 kernel_sizes=(7, 5)):
        super(BasicBlock1D, self).__init__()
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size=kernel_sizes[0],
            stride=stride, padding=kernel_sizes[0] // 2, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size=kernel_sizes[1],
            stride=1, padding=kernel_sizes[1] // 2, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet1D(nn.Module):
    """1D ResNet-18 for EMG classification"""

    def __init__(self, in_channels=256, num_classes=10, dropout=0.2):
        super(ResNet1D, self).__init__()
        self.in_channels = 64

        # Initial convolution layer
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        # Residual layers with different kernel sizes per stage
        # Stage 1: 64 channels, 2 blocks, kernel (7, 5)
        self.layer1 = self._make_layer(64, 2, stride=1, kernel_sizes=(7, 5))
        # Stage 2: 128 channels, 2 blocks, kernel (5, 3)
        self.layer2 = self._make_layer(128, 2, stride=2, kernel_sizes=(5, 3))
        # Stage 3: 256 channels, 2 blocks, kernel (3, 3)
        self.layer3 = self._make_layer(256, 2, stride=2, kernel_sizes=(3, 3))
        # Stage 4: 512 channels, 2 blocks, kernel (3, 3)
        self.layer4 = self._make_layer(512, 2, stride=2, kernel_sizes=(3, 3))

        # Global average pooling and classifier
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512, num_classes)

        # Initialize weights
        self._initialize_weights()

    def _make_layer(self, out_channels, num_blocks, stride, kernel_sizes=(3, 3)):
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv1d(self.in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

        layers = []
        layers.append(BasicBlock1D(self.in_channels, out_channels, stride, downsample, kernel_sizes))
        self.in_channels = out_channels
        for _ in range(1, num_blocks):
            layers.append(BasicBlock1D(out_channels, out_channels, kernel_sizes=kernel_sizes))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # x shape: (batch, channels, time_steps) = (batch, 256, 512)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)

        return F.softmax(x, dim=1)


def test_model():
    """Test model with sample input"""
    model = ResNet1D(in_channels=256, num_classes=10)
    x = torch.randn(8, 256, 512)
    with torch.no_grad():
        output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output sum (should be ~1): {output.sum(dim=1)}")
    return model


if __name__ == "__main__":
    test_model()
