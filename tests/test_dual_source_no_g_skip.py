from pathlib import Path
import torch
from medsam_research.dual_source_cross_attention_a import DualSourceCrossAttentionA
from medsam_research.polyp_pvt_slots import PolypPVTSlots,slots_loss
from medsam_research.polyp_pvt_workflow import load_pvt_config
from test_polyp_pvt_slots import FakeBaseline


def test_no_g_skip_matches_zero_skip_reference():
    torch.manual_seed(2)
    old=DualSourceCrossAttentionA(8,16,width=8)
    new=DualSourceCrossAttentionA(8,16,width=8,context_residual=False)
    new.load_state_dict({k:v for k,v in old.state_dict().items() if not k.startswith('context_skip.')},strict=True)
    assert not hasattr(new,'context_skip')
    with torch.no_grad():
        old.context_skip.weight.zero_();old.context_skip.bias.zero_()
    x=torch.randn(2,8,7,9);g=torch.randn(2,16,3,4)
    torch.testing.assert_close(new(x,g),old(x,g))
    new(x,g).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in new.parameters())
    with torch.no_grad():
        new.output.weight.zero_();new.output.bias.zero_()
        torch.testing.assert_close(new(x,g),x,rtol=0,atol=0)


def test_both_stages_three_heads_and_config():
    root=Path(__file__).resolve().parents[1]
    cfg=load_pvt_config(root/'configs/polyp_pvt_slots_three_head_dual_source_no_g_skip.yaml')
    old=load_pvt_config(root/'configs/polyp_pvt_slots_three_head_dual_source_a.yaml')
    assert {k for k in cfg if cfg[k]!=old[k]}=={'slots','output'}
    assert {k for k in cfg['slots'] if cfg['slots'][k]!=old['slots'][k]}=={'a1_variant','a2_variant'}
    m=PolypPVTSlots(FakeBaseline(),**dict(cfg['slots'],backend='torch',d_state=2,expand=1))
    assert all(type(a) is DualSourceCrossAttentionA and not a.context_residual and not hasattr(a,'context_skip') for a in (m.cim,m.a2))
    assert not any('context_skip' in k for k in m.state_dict())
    x=torch.randn(2,3,64,64);out=m(x)
    assert set(out)=={'final','aux3','aux4'}
    slots_loss(out,torch.rand(2,1,64,64)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    m.eval()
    with torch.no_grad():assert set(m(x))=={'final'}
