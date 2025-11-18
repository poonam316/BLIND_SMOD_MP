import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvRelu(nn.Module):
    def __init__(self, inp, out):
        super().__init__()
        self.conv = nn.Conv2d(inp, out, 3, padding=1)
        self.bn = nn.BatchNorm2d(out)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class DAC(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.d1 = nn.Conv2d(ch, ch, 3, padding=1, dilation=1)
        self.d2 = nn.Conv2d(ch, ch, 3, padding=3, dilation=3)
        self.d3 = nn.Conv2d(ch, ch, 3, padding=5, dilation=5)

    def forward(self, x):
        return x + F.relu(self.d1(x)) + F.relu(self.d2(x)) + F.relu(self.d3(x))

class RMP(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        p = self.pool(x)
        p = self.fc(p)
        return x + p

class CENet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1 = ConvRelu(3, 32)
        self.e2 = ConvRelu(32, 64)
        self.e3 = ConvRelu(64, 128)

        self.dac = DAC(128)
        self.rmp = RMP(128)

        self.u1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.u2 = nn.ConvTranspose2d(64, 32, 2, stride=2)

        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        x1 = self.e1(x)
        x2 = self.e2(F.max_pool2d(x1, 2))
        x3 = self.e3(F.max_pool2d(x2, 2))

        x3 = self.dac(x3)
        x3 = self.rmp(x3)

        x = self.u1(x3)
        x = self.u2(x)

        return self.out(x)
