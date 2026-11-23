"""
cnn_model.py - a small CNN (Convolutional Neural Network).

A CNN slides small filters over the spectrogram picture to find patterns.
Early layers find simple edges; later layers find bigger sound textures.
"""
import torch.nn as nn


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),  # find patterns
        nn.BatchNorm2d(out_channels),                                     # keep numbers stable
        nn.ReLU(),                                                        # keep only useful signals
        nn.MaxPool2d(2),                                                  # shrink the picture by half
    )


class VoiceCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(conv_block(1, 16), conv_block(16, 32), conv_block(32, 64))
        self.pool = nn.AdaptiveAvgPool2d(1)                      # average each filter to 1 number
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, 2))   # 2 outputs: REAL, AI

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)
