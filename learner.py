import torch.nn as nn


class Learner(nn.Module):
    """Sultani et al. CVPR2018 regressor. in_features=192 for STRIDE's pooled X3D features."""

    def __init__(self, in_features=192, drop=0.6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 512), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(512, 32), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(32, 1), nn.Sigmoid(),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)