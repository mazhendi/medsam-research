"""Two independent Mambas after grouped multiscale mixing and channel shuffle."""
import torch
from torch import nn
from .multiscale_spatial_a import ChannelLayerNorm
from .selective_mamba import SelectiveMamba1


def interleave_split(left, right):
    """Concat -> channel shuffle(groups=2) -> split, without spatial permutation.

    Equal even group width ensures each output contains half of each source.
    """
    if left.shape != right.shape or left.shape[1] % 2:
        raise ValueError('equal shapes and even half-width required')
    b,c,h,w=left.shape
    shuffled=torch.cat((left,right),1).reshape(b,2,c,h,w).transpose(1,2).reshape(b,2*c,h,w)
    return shuffled.chunk(2,dim=1)


class InterleavedMultiscaleB(nn.Module):
    """LN/PW -> split -> DW1/3 and DW5/7 -> shuffle -> two Mambas -> PW + X.

    Raster forward Mamba-1, not SS2D. Branch Mambas and B3/B4 are independent.
    No progressive group addition or read-write conditional parameter branch.
    """
    def __init__(self,width=32,d_state=16,d_conv=4,expand=2,backend='auto',residual=True):
        super().__init__()
        if width < 4 or width % 4:
            raise ValueError('width must be positive and divisible by four')
        self.residual=residual
        half=width//2
        self.norm=ChannelLayerNorm(width)
        self.project=nn.Conv2d(width,width,1)
        self.local=nn.ModuleList(nn.Conv2d(half,half,k,padding=k//2,groups=half) for k in (1,3,5,7))
        self.fuse_left=nn.Conv2d(width,half,1)
        self.fuse_right=nn.Conv2d(width,half,1)
        self.mamba=nn.ModuleList(SelectiveMamba1(half,d_state,d_conv,expand,backend) for _ in range(2))
        self.output=nn.Conv2d(width,width,1)

    def forward(self,x):
        b,c,h,w=x.shape
        u,v=self.project(self.norm(x)).chunk(2,dim=1)
        left=self.fuse_left(torch.cat((self.local[0](u),self.local[1](u)),1))
        right=self.fuse_right(torch.cat((self.local[2](v),self.local[3](v)),1))
        groups=interleave_split(left,right)
        restored=[m(group.flatten(2).transpose(1,2)).transpose(1,2).reshape(b,c//2,h,w)
                  for m,group in zip(self.mamba,groups)]
        result=self.output(torch.cat(restored,1))
        return x+result if self.residual else result
