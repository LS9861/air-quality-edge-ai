"""1D-CNN for air-quality classification on the ESP32-C3.

Input:  (batch, n_channels, window_size)   e.g. (batch, 15, 50)
Output: (batch, n_classes)                 logits

Design constraints (all driven by TFLite Micro on a 400 KB-SRAM MCU):
  * Only TFLM-supported ops: Conv1d (kernel>=3), BatchNorm, ReLU, MaxPool1d,
    AvgPool1d, Flatten/Dense. No LSTM, no attention, no multi-branch concat.
  * tiny channel counts (8, 16) -> ~1-2 k parameters, ~1-2 KB in int8.
  * kernel_size must stay >= 3: onnx2tf historically mis-converts kernel=1
    Conv1d nodes, and TFLM has no Conv1d (it lowers to Conv2d anyway).
  * the pooling chain is derived from `window_size` so the model adapts if you
    change the window without silently breaking the flatten size.

Run `python -m ml.src.training.model` for a shape + parameter self-test.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AirQualityCNN1D(nn.Module):
    """Small flat 1D-CNN: 2 conv blocks -> global average pool -> linear."""

    def __init__(
        self,
        in_channels: int = 15,
        n_classes: int = 3,
        window_size: int = 50,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.n_classes = int(n_classes)
        self.window_size = int(window_size)

        def block(c_in: int, c_out: int, kernel: int = 5) -> nn.Sequential:
            """Conv -> BatchNorm -> ReLU -> MaxPool(2): halves the time axis."""
            return nn.Sequential(
                nn.Conv1d(c_in, c_out, kernel_size=kernel, padding=kernel // 2),
                nn.BatchNorm1d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=2),
            )

        self.features = nn.Sequential(
            block(self.in_channels, 8),
            block(8, 16),
        )

        # Time axis after two MaxPool(2) layers. Use floor to match PyTorch.
        pooled = self.window_size
        for _ in range(2):
            pooled //= 2
        if pooled < 1:
            raise ValueError(
                f"window_size={self.window_size} is too small for two MaxPool(2) "
                "layers; use at least 4."
            )
        self._pooled = pooled

        # Global average pooling over the whole remaining time axis -> (b, 16, 1).
        # Keeps the Dense input size independent of window_size (TFLM-friendly).
        self.gap = nn.AvgPool1d(kernel_size=pooled)

        self.classifier = nn.Sequential(
            nn.Flatten(),                      # (batch, 16)
            nn.Dropout(dropout),
            nn.Linear(16, self.n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, channels, timesteps)
        x = self.features(x)
        x = self.gap(x)
        return self.classifier(x)

    # ---- convenience for the export/firmware steps ----
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_model(in_channels: int, n_classes: int, window_size: int,
                dropout: float = 0.3) -> AirQualityCNN1D:
    """Factory used by the training script (keeps construction in one place)."""
    return AirQualityCNN1D(
        in_channels=in_channels,
        n_classes=n_classes,
        window_size=window_size,
        dropout=dropout,
    )


if __name__ == "__main__":
    # Self-test: shapes through the net + parameter count, for a few windows.
    for ws in (25, 50, 64):
        m = AirQualityCNN1D(in_channels=15, n_classes=3, window_size=ws)
        out = m(torch.randn(8, 15, ws))
        print(
            f"window_size={ws:3d} -> pooled={m._pooled:3d} "
            f"output={tuple(out.shape)} params={m.n_parameters():,}"
        )
        assert out.shape == (8, 3), out.shape

    # And an odd one to prove _pooled tracks the pooling chain.
    m = AirQualityCNN1D(in_channels=15, n_classes=3, window_size=30)
    print("window_size=30 output:", tuple(m(torch.randn(2, 15, 30)).shape))

    try:
        AirQualityCNN1D(in_channels=15, n_classes=3, window_size=3)
    except ValueError as exc:
        print("Expected guard hit for window_size=3:", exc)

    print("MODEL SELF-TEST PASS")
