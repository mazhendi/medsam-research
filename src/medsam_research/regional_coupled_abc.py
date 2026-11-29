"""Candidate ABC: regional scale exchange, local-state coupling, local fusion.

These are proposed variants, not validated novelty/performance claims.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .multiscale_spatial_a import ChannelLayerNorm
from .selective_mamba import SelectiveMamba1


class RegionalScaleA(nn.Module):
    """Cross-scale attention independently within each pooled spatial region.

    No attention across regions: tokens have shape B,R,heads,3,head_dim.
    U_s -> grid pooling -> scale attention -> resize -> + U_s.
    Concat all Z_s -> channel compression -> + original X.
    """
    def __init__(self, channels, expansion=2, grid=4, heads=4):
        super().__init__()
        width=channels*expansion
        if min(channels,expansion,grid,heads)<1 or width % heads:
            raise ValueError('positive dimensions, expanded width divisible by heads required')
        self.width,self.grid,self.heads=width,grid,heads
        self.norm=ChannelLayerNorm(channels)
        self.expand=nn.Conv2d(channels,width,1)
        self.scales=nn.ModuleList(nn.Conv2d(width,width,k,padding=k//2,groups=width) for k in (3,5,7))
        self.qkv=nn.Linear(width,3*width)
        self.compress=nn.Conv2d(3*width,channels,1)

    def scale_attention(self, tokens):
        # B,R,3,C; scale axis is the length-3 attention sequence.
        b,r,s,c=tokens.shape
        q,k,v=self.qkv(tokens).reshape(b,r,s,3,self.heads,c//self.heads).permute(3,0,1,4,2,5).unbind(0)
        dtype=torch.float32 if q.dtype in (torch.float16,torch.bfloat16) else q.dtype
        scores=(q.to(dtype) @ k.to(dtype).transpose(-2,-1))*(c//self.heads)**-0.5
        mixed=scores.softmax(-1).to(v.dtype) @ v
        return mixed.permute(0,1,3,2,4).reshape(b,r,s,c)

    def forward(self,x):
        b,_,h,w=x.shape
        p=self.expand(self.norm(x))
        u=[branch(p) for branch in self.scales]
        gh,gw=min(self.grid,h),min(self.grid,w)
        tokens=torch.stack([F.adaptive_avg_pool2d(t,(gh,gw)).flatten(2).transpose(1,2) for t in u],dim=2)
        descriptors=self.scale_attention(tokens)
        z=[]
        for s,t in enumerate(u):
            regional=descriptors[:,:,s].transpose(1,2).reshape(b,self.width,gh,gw)
            z.append(t+F.interpolate(regional,size=(h,w),mode='bilinear',align_corners=False))
        return x+self.compress(torch.cat(z,dim=1))


class LocalStateCoupledB(nn.Module):
    """Parallel 2D multiscale and bidirectional raster Mamba; cross residuals.

    Reverse scan is reversed before Mamba and restored BEFORE stream fusion.
    Two independent Mamba parameter sets; B3/B4 are independent instances.
    """
    def __init__(self,width=32,d_state=16,d_conv=4,expand=2,backend='auto'):
        super().__init__()
        self.norm=ChannelLayerNorm(width)
        self.project=nn.Conv2d(width,width,1)
        self.local=nn.ModuleList(nn.Conv2d(width,width,k,padding=k//2,groups=width) for k in (3,5,7))
        self.local_fuse=nn.Conv2d(3*width,width,1)
        self.forward_mamba=SelectiveMamba1(width,d_state,d_conv,expand,backend)
        self.reverse_mamba=SelectiveMamba1(width,d_state,d_conv,expand,backend)
        self.state_fuse=nn.Conv2d(2*width,width,1)
        self.state_to_local=nn.Conv2d(width,width,3,padding=1,groups=width)
        self.local_to_state=nn.Conv2d(width,width,1)
        self.output=nn.Conv2d(2*width,width,1)

    def state_path(self,p):
        b,c,h,w=p.shape
        tokens=p.flatten(2).transpose(1,2)
        forward=self.forward_mamba(tokens)
        reverse=self.reverse_mamba(tokens.flip(1)).flip(1)
        merged=torch.cat((forward,reverse),dim=2).transpose(1,2).reshape(b,2*c,h,w)
        # 1x1 on the restored grid equals a token-wise linear projection.
        return self.state_fuse(merged)

    def couple(self,local,state):
        return (local+self.state_to_local(state), state+self.local_to_state(local))

    def forward(self,x):
        p=self.project(self.norm(x))
        local=self.local_fuse(torch.cat([branch(p) for branch in self.local],dim=1))
        state=self.state_path(p)
        l,s=self.couple(local,state)
        return x+self.output(torch.cat((l,s),dim=1))


class NormalizedNeighborhoodAttention(nn.Module):
    """Independent Q/K/V pointwise projections after per-source channel LN."""
    def __init__(self,width):
        super().__init__()
        self.norm_query=ChannelLayerNorm(width)
        self.norm_context=ChannelLayerNorm(width)
        self.query=nn.Conv2d(width,width,1)
        self.key=nn.Conv2d(width,width,1)
        self.value=nn.Conv2d(width,width,1)

    def aggregate(self,q,k,v):
        b,c,h,w=q.shape
        keys=F.unfold(k,3,padding=1).reshape(b,c,9,h*w)
        values=F.unfold(v,3,padding=1).reshape(b,c,9,h*w)
        dtype=torch.float32 if q.dtype in (torch.float16,torch.bfloat16) else q.dtype
        scores=(q.to(dtype).flatten(2).unsqueeze(2)*keys.to(dtype)).sum(1)*c**-0.5
        valid=F.unfold(q.new_ones(1,1,h,w),3,padding=1).bool()
        weights=scores.masked_fill(~valid,float('-inf')).softmax(1).to(v.dtype)
        return (weights.unsqueeze(1)*values).sum(2).reshape(b,c,h,w)

    def forward(self,query,context):
        q=self.query(self.norm_query(query))
        normalized=self.norm_context(context)
        k,v=self.key(normalized),self.value(normalized)
        if self.training and torch.is_grad_enabled():
            return checkpoint(self.aggregate,q,k,v,use_reentrant=False)
        return self.aggregate(q,k,v)


class BidirectionalNeighborhoodC(nn.Module):
    """Two local messages, per-stream concatenation, final concatenation/PW.

    Not the earlier BidirectionalLocalC: no AFF selector, local DW projection,
    branch MLP or final source-softmax. No extra residual or prediction head.
    """
    def __init__(self,width=32):
        super().__init__()
        self.fine=nn.Conv2d(width,width,1)
        self.deep=nn.Conv2d(width,width,1)
        self.deep_to_fine=NormalizedNeighborhoodAttention(width)
        self.fine_to_deep=NormalizedNeighborhoodAttention(width)
        self.fuse_fine=nn.Conv2d(2*width,width,1)
        self.fuse_deep=nn.Conv2d(2*width,width,1)
        self.output=nn.Conv2d(2*width,width,1)

    def forward(self,fine,deep):
        x=self.fine(fine)
        y=self.deep(F.interpolate(deep,size=fine.shape[-2:],mode='bilinear',align_corners=False))
        xy=self.deep_to_fine(x,y)
        yx=self.fine_to_deep(y,x)
        left=self.fuse_fine(torch.cat((x,xy),dim=1))
        right=self.fuse_deep(torch.cat((y,yx),dim=1))
        return self.output(torch.cat((left,right),dim=1))
