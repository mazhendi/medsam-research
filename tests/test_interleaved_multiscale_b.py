from pathlib import Path
import pytest
import torch
from medsam_research.interleaved_multiscale_b import InterleavedMultiscaleB,interleave_split
from medsam_research.multiscale_cross_attention_a import MultiscaleCrossAttentionA
from medsam_research.abc_decoder import ChannelSpatialC
from medsam_research.polyp_pvt_slots import PolypPVTSlots,slots_loss,validate_slot_options
from medsam_research.polyp_pvt_workflow import load_pvt_config
from test_polyp_pvt_slots import FakeBaseline


def test_channel_shuffle_routes_both_sources_without_spatial_mix():
    l=torch.arange(16.).reshape(1,4,2,2)
    r=l+100
    a,b=interleave_split(l,r)
    torch.testing.assert_close(a,torch.stack([l[:,0],r[:,0],l[:,1],r[:,1]],1))
    torch.testing.assert_close(b,torch.stack([l[:,2],r[:,2],l[:,3],r[:,3]],1))


@pytest.mark.parametrize('size',[11,22])
def test_native_grids_gradients_and_residual(size):
    m=InterleavedMultiscaleB(d_state=2,expand=1,backend='torch')
    assert [c.kernel_size for c in m.local]==[(k,k) for k in (1,3,5,7)]
    assert not set(map(id,m.mamba[0].parameters())) & set(map(id,m.mamba[1].parameters()))
    x=torch.randn(2,32,size,size)
    y=m(x)
    assert y.shape==x.shape
    y.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    with torch.no_grad():
        m.output.weight.zero_();m.output.bias.zero_()
        torch.testing.assert_close(m(x),x,rtol=0,atol=0)


def test_cross_a_original_c_three_heads_and_reload():
    root=Path(__file__).resolve().parents[1]
    cfg=load_pvt_config(root/'configs/polyp_pvt_slots_three_head_cross_a_interleaved_b.yaml')
    old=load_pvt_config(root/'configs/polyp_pvt_slots_three_head_cross_attention_a.yaml')
    assert {k for k in cfg if cfg[k]!=old[k]}=={'slots','output'}
    assert {k for k in cfg['slots'] if cfg['slots'][k]!=old['slots'].get(k)}=={'b_variant','b_residual'}
    options=dict(cfg['slots'],backend='torch',d_state=2,expand=1)
    m=PolypPVTSlots(FakeBaseline(),**options)
    assert type(m.cim) is MultiscaleCrossAttentionA and type(m.a2) is MultiscaleCrossAttentionA
    assert type(m.SAM) is ChannelSpatialC and m.fusion=='aligned'
    assert type(m.b3) is InterleavedMultiscaleB and type(m.b4) is InterleavedMultiscaleB
    assert not set(map(id,m.b3.parameters())) & set(map(id,m.b4.parameters()))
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
    with pytest.raises(ValueError):validate_slot_options(dict(cfg['slots'],b_residual=False))
    with pytest.raises(ValueError):validate_slot_options(dict(cfg['slots'],b_scan='axial'))
