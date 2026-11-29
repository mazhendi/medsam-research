from pathlib import Path
import pytest
import torch
from medsam_research.adaptive_scale_a import AdaptiveScaleA
from medsam_research.polyp_pvt_slots import PolypPVTSlots,slots_loss
from medsam_research.polyp_pvt_workflow import load_pvt_config
from medsam_research.abc_decoder import LocalMambaB,ChannelSpatialC
from test_polyp_pvt_slots import FakeBaseline


def test_scale_softmax_and_uniform_reference():
    m=AdaptiveScaleA(8).double()
    x=torch.randn(2,8,5,7,dtype=torch.double)
    with torch.no_grad():m.selector.weight.zero_();m.selector.bias.zero_()
    fs,w=m.prepare(x)
    assert w.shape==(2,3,5,7)
    torch.testing.assert_close(w,torch.full_like(w,1/3))
    torch.testing.assert_close(w.sum(1),torch.ones_like(w[:,0]))
    z=x+m.output(sum(fs)/3)
    torch.testing.assert_close(m(x),z+m.ffn(m.norm2(z)))


@pytest.mark.parametrize('channels,size',[(64,88),(128,44)])
def test_native_grid_gradient_and_residual(channels,size):
    m=AdaptiveScaleA(channels)
    assert [s.dilation for s in m.scales]==[(1,1),(2,2),(3,3)]
    x=torch.randn(1,channels,size,size)
    y=m(x)
    assert y.shape==x.shape
    y.square().mean().backward()
    for name,p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name
    assert m.selector.weight.grad.abs().sum()>0
    with torch.no_grad():
        m.output.weight.zero_();m.output.bias.zero_()
        m.ffn[-1].weight.zero_();m.ffn[-1].bias.zero_()
        torch.testing.assert_close(m(x),x,rtol=0,atol=0)


def test_original_three_head_integration_and_reload():
    root=Path(__file__).resolve().parents[1]
    cfg=load_pvt_config(root/'configs/polyp_pvt_slots_three_head_adaptive_scale_a.yaml')
    old=load_pvt_config(root/'configs/polyp_pvt_slots_three_head.yaml')
    assert {k for k in cfg if cfg[k]!=old[k]}=={'slots','output'}
    assert {k for k in cfg['slots'] if cfg['slots'][k]!=old['slots'].get(k)}=={'a1_variant','a2_variant'}
    options=dict(cfg['slots'],backend='torch',d_state=2,expand=1)
    m=PolypPVTSlots(FakeBaseline(),**options)
    assert type(m.cim) is AdaptiveScaleA and type(m.a2) is AdaptiveScaleA
    assert not m.a1_cross and not m.a2_cross
    assert type(m.b3) is LocalMambaB and type(m.b4) is LocalMambaB
    assert type(m.SAM) is ChannelSpatialC and m.fusion=='aligned'
    x=torch.randn(2,3,64,64);out=m(x)
    assert set(out)=={'final','aux3','aux4'}
    slots_loss(out,torch.rand(2,1,64,64)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    copy=PolypPVTSlots(FakeBaseline(),**options);copy.load_state_dict(m.state_dict(),strict=True)
    m.eval();copy.eval()
    with torch.no_grad():
        assert set(m(x))=={'final'}
        torch.testing.assert_close(m(x)['final'],copy(x)['final'],rtol=0,atol=0)
