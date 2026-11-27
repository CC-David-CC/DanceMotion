"""One image-only, from-scratch regression model for the Step69 fit diagnostic.

The input is a float32 RGB tensor in [0, 1], N x 3 x 360 x 640.  The
unconstrained output is N x 32 x 2 in original-image-width units for BOTH
coordinates.  Neither source identities nor camera/pose metadata enter forward.
"""
from __future__ import annotations

import torch
from torch import nn


MODEL_SPEC = {
    "name": "dancemotion.step69.full_frame_cnn.v1",
    "input_size_wh": [640, 360],
    "input_channels": 3,
    "input_scaling": "uint8_RGB / 255; no data-dependent normalization",
    "conv_channels": [16, 24, 32, 48, 64],
    "conv_kernel": 3,
    "conv_stride": 2,
    "conv_padding": 1,
    "activation": "SiLU",
    "final_feature_shape_chw": [64, 12, 20],
    "hidden_units": 128,
    "output_shape": [32, 2],
    "output_coordinates": "unbounded_xy / original_image_width_for_both_axes",
    "parameter_count": 2026920,
    "pretrained_weights": False,
    "batch_normalization": False,
    "dropout": False,
}


class PoseRegressor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        channels = 3
        for next_channels in MODEL_SPEC["conv_channels"]:
            layers.extend((nn.Conv2d(channels, next_channels, 3, stride=2, padding=1), nn.SiLU()))
            channels = next_channels
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 12 * 20, 128), nn.SiLU(), nn.Linear(128, 64))

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        if not isinstance(rgb, torch.Tensor) or rgb.ndim != 4 or tuple(rgb.shape[1:]) != (3, 360, 640):
            raise ValueError("The model accepts only N x 3 x 360 x 640 image tensors")
        if rgb.dtype != torch.float32:
            raise ValueError("Step69 uses float32 image tensors")
        return self.head(self.features(rgb)).reshape(rgb.shape[0], 32, 2)


def build_model() -> PoseRegressor:
    model = PoseRegressor()
    if sum(p.numel() for p in model.parameters()) != MODEL_SPEC["parameter_count"]:
        raise RuntimeError("The declared model parameter count changed")
    return model
