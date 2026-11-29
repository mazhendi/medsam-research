from pathlib import Path
import pytest
import torch
from medsam_research.directional_spatial_a import DirectionalSpatialA
from medsam_research.abc_decoder import SpatialContextA,LocalMambaB,ChannelSpatialC
from medsam_research.polyp_pvt_slots import PolypPVTSlots,slots_loss
from medsam_research.polyp_pvt_workflow import load_pvt_config
from test_polyp_pvt_slots import FakeBaseline


def test_context_state_and_spatial_equation():
    old=SpatialContextA(8,residual=False).double()
    new=DirectionalSpatialA(8).double()
    # All parameters outside spatial branch keep original structure and shapes.
    original={k:v for k,v in old.state_dict().items() if not k.startswith('spatial.')}
    candidate={k:v for k,v in new.state_dict().items() if not k.startswith('spatial.')}
    assert original.keys()==candidate.keys()
    assert all(original[k].shape==candidate[k].shape for k in original)
    new.load_state_dict(dict(new.state_dict(),**original))
    x=torch.randn(2,8,5,7,dtype=torch.double)
    p=new.project(x);gate=new.spatial
    u=gate.local(p)
    expected_gate=torch.sigmoid(gate.project(gate.horizontal(u)+gate.vertical(u)))
    torch.testing.assert_close(gate(p),expected_gate)
    context=new.context_mix(sum(branch(p) for branch in new.context))*p
    torch.testing.assert_close(new(x),new.fuse(torch.cat((expected_gate*p,context),1)))
    with torch.no_grad():
        new.fuse.weight.zero_();new.fuse.bias.zero_()
        assert torch.count_nonzero(new(x))==0  # no hidden outer residual


@pytest.mark.parametrize('channels,size',[(64,88),(128,44)])
def test_native_grid_gradients(channels,size):
    m=DirectionalSpatialA(channels)
    assert not m.residual
    assert m.spatial.horizontal.kernel_size==(1,5)
    assert m.spatial.vertical.kernel_size==(5,1)
    assert [c.kernel_size for c in m.context]==[(3,3),(5,5),(7,7)]
    x=torch.randn(1,channels,size,size)
    y=m(x)
    assert y.shape==x.shape
    y.square().mean().backward()
    for name,p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name
    assert m.spatial.horizontal.weight.grad.abs().sum()>0
    assert m.spatial.vertical.weight.grad.abs().sum()>0


def test_original_three_head_integration_and_reload():
    root=Path(__file__).resolve().parents[1]
    cfg=load_pvt_config(root/'configs/polyp_pvt_slots_three_head_directional_spatial_a.yaml')
    old=load_pvt_config(root/'configs/polyp_pvt_slots_three_head.yaml')
    assert {k for k in cfg if cfg[k]!=old[k]}=={'slots','output'}
    assert {k for k in cfg['slots'] if cfg['slots'][k]!=old['slots'].get(k)}=={'a1_variant','a2_variant'}
    opts=dict(cfg['slots'],backend='torch',d_state=2,expand=1)
    m=PolypPVTSlots(FakeBaseline(),**opts)
    assert type(m.cim) is DirectionalSpatialA and type(m.a2) is DirectionalSpatialA
    assert not m.a1_cross and not m.a2_cross
    assert not set(map(id,m.cim.parameters())) & set(map(id,m.a2.parameters()))
    assert type(m.b3) is LocalMambaB and type(m.b4) is LocalMambaB
    assert type(m.SAM) is ChannelSpatialC and m.fusion=='aligned'
    x=torch.randn(2,3,64,64);out=m(x)
    assert set(out)=={'final','aux3','aux4'}
    slots_loss(out,torch.rand(2,1,64,64),cfg['aux_weights']).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    restored=PolypPVTSlots(FakeBaseline(),**opts)
    restored.load_state_dict(m.state_dict(),strict=True)
    m.eval();restored.eval()
    with torch.no_grad():
        assert set(m(x))=={'final'}
        torch.testing.assert_close(m(x)['final'],restored(x)['final'],rtol=0,atol=0)
