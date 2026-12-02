import torch.nn as nn


class SmallCNN(nn.Module):
    """HW2：2 個 VGG 式區塊（Conv-BN-ReLU ×2 + MaxPool）+ GAP + Dropout + Linear，約 3.7 萬參數"""

    def __init__(self, in_channels=1, n_cls=2, c1=24, c2=48, p_drop=0.2):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2))

        self.block1 = block(in_channels, c1)
        self.block2 = block(c1, c2)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(p_drop)
        self.fc = nn.Linear(c2, n_cls)

    def features(self, x):
        return self.block2(self.block1(x))

    def forward(self, x):
        return self.fc(self.drop(self.gap(self.features(x)).flatten(1)))