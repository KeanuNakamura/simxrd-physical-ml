import torch
import torch.nn as nn
import numpy as np
from pathlib import Path


class StrainCNN(nn.Module):

    def __init__(self):
        super().__init__()

        # CNN Feature Extraction
        self.conv1 = nn.Conv1d(1, 16, kernel_size=7, padding=3)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=5, padding=2)
        self.pool = nn.AvgPool1d(2)
        self.conv3 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
        self.adaptive_pool = nn.AdaptiveAvgPool1d(128)

        # Representation
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(64 * 128, 64)

        # Regression Head
        self.regressor = nn.Linear(64, 1)
        self.relu = nn.ReLU()

    def forward(self, x):

        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = self.relu(self.conv3(x))
        x = self.adaptive_pool(x)

        x = self.flatten(x)
        z = self.relu(self.fc(x))

        y = self.regressor(z)

        return y, z


if __name__ == "__main__":

    # Reproducibility
    torch.manual_seed(20261102)

    # Load actual Smoke XRD
    path = Path(
        "db_expansion/dataset_v1/"
        "production_smoke_3x30_v1/chunks/"
        "structure_0000.npz"
    )

    with np.load(path, allow_pickle=False) as data:
        xrd = np.asarray(
            data["perturbed_xrd"][:16],
            dtype=np.float32
        )

    # Shape: (16, 3500) -> (16, 1, 3500)
    x = torch.from_numpy(xrd).unsqueeze(1)

    # Initialize CNN
    model = StrainCNN()
    model.eval()

    # Forward without training
    with torch.no_grad():
        prediction, z = model(x)

    # Validation
    assert x.shape == (16, 1, 3500)
    assert prediction.shape == (16, 1)
    assert z.shape == (16, 64)
    assert torch.isfinite(prediction).all()

    print("Input:", x.shape)
    print("Representation:", z.shape)
    print("Prediction:", prediction.shape)
    print("First 5 predictions:", prediction[:5, 0].tolist())
    print("Actual XRD Forward Test: PASS")
