import torch
import torch.nn as nn

# ---------- init ----------
def weights_init(m):
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)

# ---------- simple classifiers (kept for API parity) ----------
class FCNN(nn.Module):
    def __init__(self, in_dim=28*28, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, 300), nn.ReLU(),
            nn.Linear(300, 300), nn.ReLU(),
            nn.Linear(300, num_classes)
        )
        self.apply(weights_init)

    def forward(self, x): return self.net(x)

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.cls = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*7*7, 128), nn.ReLU(),
            nn.Linear(128, num_classes)
        )
        self.apply(weights_init)

    def forward(self, x): return self.cls(self.features(x))

# ---------- GAN v2 ----------
class MNISTGeneratorV2(nn.Module):
    """z_dim=128, BatchNorm1d, LeakyReLU(0.1), Tanh output"""
    def __init__(self, z_dim=128, img_dim=28*28):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, 256), nn.BatchNorm1d(256), nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(256, 512), nn.BatchNorm1d(512), nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(512, 1024), nn.BatchNorm1d(1024), nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(1024, img_dim), nn.Tanh()
        )
        self.apply(weights_init)

    def forward(self, z): return self.net(z)

class MNISTDiscriminatorV2(nn.Module):
    """Logits output (no Sigmoid) -> use BCEWithLogitsLoss"""
    def __init__(self, img_dim=28*28):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(img_dim, 512), nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(512, 256), nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(256, 1)
        )
        self.apply(weights_init)

    def forward(self, x): return self.net(x)

def get_model(name: str):
    n = name.upper()
    if n == "FCNN": return FCNN()
    if n == "CNN":  return SimpleCNN()
    if n in ("GAN", "GAN_V2"):
        G = MNISTGeneratorV2()
        D = MNISTDiscriminatorV2()
        return {"generator": G, "discriminator": D}
    raise ValueError(f"Unknown model name: {name}")
