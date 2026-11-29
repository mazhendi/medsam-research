import math
from pathlib import Path
import pytest
import torch
from medsam_research.joint_key_cross_attention_a import JointKeyCrossAttentionA
from medsam_research.polyp_pvt_slots import PolypPVTSlots,slots_loss
from medsam_research.polyp_pvt_workflow import load_pvt_config
from medsam_research.abc_decoder import LocalMambaB,ChannelSpatialC
from test_polyp_pvt_slots import FakeBaseline


def test_joint_key_scores_equal_sum_of_two_scores():
    m=JointKeyCrossAttentionA(4,8,width=4,heads=2).double()
    q,kx,kg,v=[torch.randn(1,4,3,4,dtype=torch.double) for _ in range(4)]
    actual=m.local_attention(q,(kx+kg)/math.sqrt(2),v)
    expected=torch.zeros_like(actual)
    for y in range(3):
        for x in range(4):
            for head in range(2):
                sl=slice(2*head,2*head+2)
                points=[(yy,xx) for yy in range(max(0,y-2),min(3,y+3)) for xx in range(max(0,x-2),min(4,x+3))]
                scores=torch.stack([((q[0,sl,y,x]*kx[0,sl,yy,xx]).sum()+(q[0,sl,y,x]*kg[0,sl,yy,xx]).sum())/math.sqrt(4) for yy,xx in points])
                values=torch.stack([v[0,sl,yy,xx] for yy,xx in points])
                expected[0,sl,y,x]=(scores.softmax(0)[:,None]*values).sum(0)
    torch.testing.assert_close(actual,expected)


@pytest.mark.parametrize('channels,context,width,size',[(64,128,32,88),(128,320,64,44)])
def test_native_grid_backward_and_only_x_skip(channels,context,width,size):
    m=JointKeyCrossAttentionA(channels,context,width)
    assert not hasattr(m,'shallow_value') and not hasattr(m,'context_skip')
    x=torch.randn(1,channels,size,size,requires_grad=True)
    g=torch.randn(1,context,size//2,size//2,requires_grad=True)
    y=m(x,g)
    assert y.shape==x.shape
    y.square().mean().backward()
    for name,p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name
    assert m.shallow_key.weight.grad.abs().sum()>0
    m.eval()
    with torch.no_grad():
        torch.testing.assert_close(m(x,g),y)
        m.output.weight.zero_();m.output.bias.zero_()
        torch.testing.assert_close(m(x,g),x,rtol=0,atol=0)


def test_config_integration_and_state_reload():
    root=Path(__file__).resolve().parents[1]
    cfg=load_pvt_config(root/'configs/polyp_pvt_slots_three_head_joint_key_a.yaml')
    base=load_pvt_config(root/'configs/polyp_pvt_slots_three_head_cross_attention_a.yaml')
    assert {k for k in cfg if cfg[k]!=base[k]}=={'slots','output'}
    assert {k for k in cfg['slots'] if cfg['slots'][k]!=base['slots'][k]}=={'a1_variant','a2_variant'}
    options=dict(cfg['slots'],backend='torch',d_state=2,expand=1)
    m=PolypPVTSlots(FakeBaseline(),**options)
    assert type(m.cim) is JointKeyCrossAttentionA and type(m.a2) is JointKeyCrossAttentionA
    assert not set(map(id,m.cim.parameters())) & set(map(id,m.a2.parameters()))
    assert type(m.b3) is LocalMambaB and type(m.b4) is LocalMambaB
    assert type(m.SAM) is ChannelSpatialC and m.fusion=='aligned'
    x=torch.randn(2,3,64,64);out=m(x)
    assert set(out)=={'final','aux3','aux4'}
    slots_loss(out,torch.rand(2,1,64,64)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    restored=PolypPVTSlots(FakeBaseline(),**options)
    restored.load_state_dict(m.state_dict(),strict=True)
    m.eval();restored.eval()
    with torch.no_grad():
        assert set(m(x))=={'final'}
        torch.testing.assert_close(m(x)['final'],restored(x)['final'],rtol=0,atol=0)
