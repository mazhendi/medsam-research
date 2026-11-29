from pathlib import Path
import pytest
import torch
from torch import nn
from medsam_research.regional_coupled_abc import (
    RegionalScaleA,LocalStateCoupledB,NormalizedNeighborhoodAttention,BidirectionalNeighborhoodC)
from medsam_research.polyp_pvt_slots import PolypPVTSlots,slots_loss,validate_slot_options
from medsam_research.polyp_pvt_workflow import load_pvt_config
from test_polyp_pvt_slots import FakeBaseline


def test_scale_attention_explicit_reference_and_region_isolation():
    m=RegionalScaleA(4,expansion=2,heads=2).double()
    tokens=torch.randn(1,4,3,8,dtype=torch.double)
    actual=m.scale_attention(tokens)
    expected=torch.empty_like(actual)
    for region in range(4):
        q,k,v=m.qkv(tokens[0,region]).chunk(3,-1)
        parts=[]
        for head in range(2):
            sl=slice(head*4,head*4+4)
            weights=(q[:,sl]@k[:,sl].T/2).softmax(-1)
            parts.append(weights@v[:,sl])
        expected[0,region]=torch.cat(parts,-1)
    torch.testing.assert_close(actual,expected)
    changed=tokens.clone();changed[:,2]+=10
    torch.testing.assert_close(m.scale_attention(changed)[:,[0,1,3]],actual[:,[0,1,3]],rtol=0,atol=0)


@pytest.mark.parametrize('channels,size',[(64,88),(128,44)])
def test_a_native_grid_and_gradient(channels,size):
    m=RegionalScaleA(channels)
    x=torch.randn(1,channels,size,size)
    out=m(x)
    assert out.shape==x.shape
    out.square().mean().backward()
    for name,p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name
    with torch.no_grad():
        m.compress.weight.zero_();m.compress.bias.zero_()
        torch.testing.assert_close(m(x),x,rtol=0,atol=0)


class CumulativeRecorder(nn.Module):
    def __init__(self):
        super().__init__();self.seen=None
    def forward(self,x):
        self.seen=x.detach().clone()
        return x.cumsum(1)


def test_b_reverse_order_restored_before_fusion():
    m=LocalStateCoupledB(4,d_state=2,expand=1,backend='torch')
    forward,reverse=CumulativeRecorder(),CumulativeRecorder()
    m.forward_mamba=forward;m.reverse_mamba=reverse
    p=torch.arange(24.).reshape(1,4,2,3)
    tokens=p.flatten(2).transpose(1,2)
    out=m.state_path(p)
    torch.testing.assert_close(forward.seen,tokens)
    torch.testing.assert_close(reverse.seen,tokens.flip(1))
    expected=torch.cat((tokens.cumsum(1),tokens.flip(1).cumsum(1).flip(1)),2).transpose(1,2).reshape(1,8,2,3)
    torch.testing.assert_close(out,m.state_fuse(expected))
    l,s=torch.randn_like(p),torch.randn_like(p)
    lp,sp=m.couple(l,s)
    torch.testing.assert_close(lp,l+m.state_to_local(s))
    torch.testing.assert_close(sp,s+m.local_to_state(l))


@pytest.mark.parametrize('size',[11,22])
def test_b_native_gradient_and_identity_skip(size):
    m=LocalStateCoupledB(d_state=2,expand=1,backend='torch')
    assert not set(map(id,m.forward_mamba.parameters())) & set(map(id,m.reverse_mamba.parameters()))
    x=torch.randn(1,32,size,size);out=m(x)
    assert out.shape==x.shape
    out.square().mean().backward()
    for name,p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name
    with torch.no_grad():
        m.output.weight.zero_();m.output.bias.zero_()
        torch.testing.assert_close(m(x),x,rtol=0,atol=0)


@pytest.mark.parametrize('shape',[(3,4),(1,1)])
def test_c_attention_explicit_valid_neighbor_reference(shape):
    h,w=shape
    m=NormalizedNeighborhoodAttention(4).double()
    q,k,v=[torch.randn(1,4,h,w,dtype=torch.double,requires_grad=True) for _ in range(3)]
    actual=m.aggregate(q,k,v)
    expected=torch.zeros_like(actual)
    for y in range(h):
        for x in range(w):
            positions=[(yy,xx) for yy in range(max(0,y-1),min(h,y+2)) for xx in range(max(0,x-1),min(w,x+2))]
            scores=torch.stack([(q[0,:,y,x]*k[0,:,yy,xx]).sum()/2 for yy,xx in positions])
            values=torch.stack([v[0,:,yy,xx] for yy,xx in positions])
            expected[0,:,y,x]=(scores.softmax(0)[:,None]*values).sum(0)
    torch.testing.assert_close(actual,expected)
    actual.square().mean().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (q,k,v))


def test_c_native_directions_alignment_and_backward():
    m=BidirectionalNeighborhoodC()
    assert not hasattr(m,'global_select') and not hasattr(m,'local_select')
    assert not set(map(id,m.deep_to_fine.parameters())) & set(map(id,m.fine_to_deep.parameters()))
    x=torch.randn(1,32,44,44,requires_grad=True)
    y=torch.randn(1,32,22,22,requires_grad=True)
    out=m(x,y)
    assert out.shape==x.shape
    out.square().mean().backward()
    assert x.grad.abs().sum()>0 and y.grad.abs().sum()>0
    for name,p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name


def test_full_candidate_config_three_heads_and_checkpoint():
    root=Path(__file__).resolve().parents[1]
    cfg=load_pvt_config(root/'configs/polyp_pvt_slots_three_head_regional_coupled_abc.yaml')
    old=load_pvt_config(root/'configs/polyp_pvt_slots_three_head.yaml')
    assert {k for k in cfg if cfg[k]!=old[k]}=={'slots','output'}
    assert {k for k in cfg['slots'] if cfg['slots'][k]!=old['slots'].get(k)}=={'a1_variant','a2_variant','b_variant','b_residual','c_variant'}
    opts=dict(cfg['slots'],d_state=2,expand=1,backend='torch')
    m=PolypPVTSlots(FakeBaseline(),**opts)
    assert type(m.cim) is RegionalScaleA and type(m.a2) is RegionalScaleA
    assert type(m.b3) is LocalStateCoupledB and type(m.b4) is LocalStateCoupledB
    assert type(m.SAM) is BidirectionalNeighborhoodC
    assert m.fusion=='aligned' and not m.a1_cross and not m.a2_cross
    assert not set(map(id,m.cim.parameters())) & set(map(id,m.a2.parameters()))
    assert not set(map(id,m.b3.parameters())) & set(map(id,m.b4.parameters()))
    sizes=[]
    m.SAM.register_forward_pre_hook(lambda _,args:sizes.extend(t.shape[-2:] for t in args))
    x=torch.randn(2,3,64,64)
    out=m(x)
    assert set(out)=={'final','aux3','aux4'}
    assert sizes==[torch.Size([8,8])]*2
    slots_loss(out,torch.rand(2,1,64,64),cfg['aux_weights']).backward()
    for name,p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name
    restored=PolypPVTSlots(FakeBaseline(),**opts)
    restored.load_state_dict(m.state_dict(),strict=True)
    m.eval();restored.eval()
    with torch.no_grad():
        assert set(m(x))=={'final'}
        torch.testing.assert_close(m(x)['final'],restored(x)['final'],rtol=0,atol=0)
    with pytest.raises(ValueError):validate_slot_options(dict(cfg['slots'],b_residual=False))
    with pytest.raises(ValueError):validate_slot_options(dict(cfg['slots'],b_scan='axial'))
