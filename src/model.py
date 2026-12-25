import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

def build_generator():
    gen_model = smp.UnetPlusPlus(encoder_name="resnext50_32x4d", encoder_weights="ssl", in_channels=1, classes=1, activation="sigmoid")
    for block in gen_model.decoder.blocks.values():
        block.interpolation_mode = "bilinear"
    return gen_model

class PatchDiscriminator(nn.Module):
    def __init__(self, input_dim=2):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(input_dim, 64, 4, stride=2, padding=1),
                nn.LeakyReLU(0.2)
            ),
            nn.Sequential(
                nn.Conv2d(64, 128, 4, stride=2, padding=1),
                nn.InstanceNorm2d(128),
                nn.LeakyReLU(0.2)
            ),
            nn.Sequential(
                nn.Conv2d(128, 256, 4, stride=2, padding=1),
                nn.InstanceNorm2d(256),
                nn.LeakyReLU(0.2)
            ),
            nn.Sequential(
                nn.Conv2d(256, 512, 4, stride=1, padding=1),
                nn.InstanceNorm2d(512),
                nn.LeakyReLU(0.2)
            ),
            nn.Conv2d(512, 1, 4, padding=1),  # output — not a block, no activation
        ])

    def forward(self, lq, target, return_feats=False):
        x = torch.cat([lq, target], dim=1)
        feats = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if return_feats and i < len(self.blocks) - 1:  # skip output layer
                feats.append(x)
        return (x, feats) if return_feats else x
