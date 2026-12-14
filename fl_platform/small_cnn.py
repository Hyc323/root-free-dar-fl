"""集中式训练和后续 FedAvg 共用的轻量分类模型。"""
from torch import nn


class SmallCNN(nn.Module):
    """输入 [批量, 3, 32, 32]，输出 num_classes 类的原始分数（默认 CIFAR-10）。"""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32×32 -> 16×16
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16×16 -> 8×8
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 8×8 -> 4×4
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, images):
        # CrossEntropyLoss 直接接收原始分数，这里不加 softmax。
        return self.classifier(self.features(images))
