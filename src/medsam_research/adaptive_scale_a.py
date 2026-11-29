"""Per-position scale selection followed by a local convolutional FFN."""
import torch
from torch import nn
from .multiscale_spatial_a import ChannelLayerNorm


class AdaptiveScaleA(nn.Module):
    """Two pre-LN residuals; scale softmax is shared across channels.

    z = x + PW(sum_s softmax(selector(cat(Fs)))_s * Fs)
    y = z + PW_down(GELU(DW3(PW_up(LN(z)))))
    Fs = DW3_dilation_s(PW(LN(x))), s=1,2,3.
    """
    def __init__(self, channels, expansion=2):
        super().__init__()
        if channels < 1 or expansion < 1 or not isinstance(expansion, int):
            raise ValueError('positive channels and integer expansion required')
        self.norm1 = ChannelLayerNorm(channels)
        self.project = nn.Conv2d(channels, channels, 1)
        self.scales = nn.ModuleList(nn.Conv2d(channels, channels, 3, padding=d,
                                             dilation=d, groups=channels) for d in (1,2,3))
        self.selector = nn.Conv2d(3*channels, 3, 1)
        self.output = nn.Conv2d(channels, channels, 1)
        self.norm2 = ChannelLayerNorm(channels)
        self.ffn = nn.Sequential(nn.Conv2d(channels, channels*expansion, 1),
                                 nn.Conv2d(channels*expansion, channels*expansion, 3,
                                           padding=1, groups=channels*expansion),
                                 nn.GELU(), nn.Conv2d(channels*expansion, channels, 1))

    def prepare(self, x):
        p = self.project(self.norm1(x))
        features = [branch(p) for branch in self.scales]
        logits = self.selector(torch.cat(features, dim=1))
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        weights = logits.softmax(dim=1)
        return features, weights

    def forward(self, x):
        features, weights = self.prepare(x)
        mixed = sum(weights[:, i:i+1].to(f.dtype)*f for i,f in enumerate(features))
        z = x + self.output(mixed)
        return z + self.ffn(self.norm2(z))
