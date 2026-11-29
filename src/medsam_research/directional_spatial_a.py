"""Original A with directional convolutions added only to the spatial gate."""
from torch import nn
from .abc_decoder import SpatialContextA


class DirectionalSpatialGate(nn.Module):
    """DW3 -> parallel DW1x5/DW5x1 -> sum -> PW -> sigmoid."""
    def __init__(self, channels):
        super().__init__()
        self.local = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.horizontal = nn.Conv2d(channels, channels, (1,5), padding=(0,2), groups=channels)
        self.vertical = nn.Conv2d(channels, channels, (5,1), padding=(2,0), groups=channels)
        self.project = nn.Conv2d(channels, channels, 1)
        self.activate = nn.Sigmoid()

    def forward(self, p):
        local = self.local(p)
        return self.activate(self.project(self.horizontal(local) + self.vertical(local)))


class DirectionalSpatialA(SpatialContextA):
    """Same original context/fuse/forward; only replaces self.spatial.

    No outer residual, LN, FFN, gamma, branch averaging or extra activation.
    Independent filters in the horizontal and vertical spatial branches.
    """
    def __init__(self, channels):
        super().__init__(channels, residual=False)
        self.spatial = DirectionalSpatialGate(channels)
