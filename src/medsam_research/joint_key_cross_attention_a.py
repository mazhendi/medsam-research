"""Single deep value stream, with shallow and deep keys for local matching."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .multiscale_cross_attention_a import MultiscaleCrossAttentionA


class JointKeyCrossAttentionA(MultiscaleCrossAttentionA):
    """Q = Q(LN(X)); K = (Kx(LN(X)) + Kg(H)) / sqrt(2); V = Vg(H).

    Only the key source changes relative to the single-value cross-attention A.
    One softmax, one deep value aggregation, and the original X residual.
    """
    def __init__(self, channels, context_channels, width=32, heads=4):
        super().__init__(channels, context_channels, width, heads)
        self.shallow_key = nn.Conv2d(channels, width, 1)

    def forward(self, x, context):
        nx = self.norm_x(x)
        q = self.query(nx)
        kx = self.shallow_key(nx)
        p = self.context_project(context)
        h = self.context_fuse(torch.cat([branch(p) for branch in self.scales], dim=1))
        h = self.norm_h(F.interpolate(h, size=x.shape[-2:], mode='bilinear', align_corners=False))
        k = (kx + self.key(h)) / math.sqrt(2)
        v = self.value(h)
        if self.training and torch.is_grad_enabled():
            result = checkpoint(self.local_attention, q, k, v, use_reentrant=False)
        else:
            result = self.local_attention(q, k, v)
        return x + self.output(result)
