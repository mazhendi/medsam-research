# Candidate regional / coupled / neighborhood ABC

Config: `configs/polyp_pvt_slots_three_head_regional_coupled_abc.yaml`.
This implements the latest three candidate diagrams, NOT the previously failed
adaptive-scale A, interleaved B or earlier bidirectional-local C.
All three candidates replace original modules in the original three-head graph.
No encoder, aligned fusion topology, output grid, prediction head or loss change.

## A: RegionalScaleA (both F1 and F2)

```
P = PW_expand(LN(X)), expansion=2
Us = DW_kernel_s(P), kernels=3,5,7
Ts = adaptive_avg_pool(Us, grid4x4)
T = stack_scales(T1,T2,T3)  # B,regions,3,expanded_channels
R = multihead_attention_across_scales(T), heads=4
Zs = Us + resize(Rs, original_grid)
Y = X + PW_compress(cat(Z1,Z2,Z3))
```

Attention is ONLY across three scales within the SAME region, independently for
each pooled region. It is not global spatial attention and not a softmax selector
that collapses three feature maps into one. Grid shrinks to min(4,H),min(4,W) for
tiny smoke-test grids. QKV projections are shared across regions/scales within a
block; A1 and A2 parameters are independent. Each DW branch has full expanded
width, not a third of it. No GELU, second FFN, scale gates or gamma is silently
added. The name FFN in the concept diagram refers to channel expansion/compression
around scale interaction, not an extra conventional two-layer FFN. In the diagram,
all three descriptors R1/R2/R3 must come AFTER attention-times-V; any line drawn
from an intermediate attention box is schematic, not an additional computation.

## B: LocalStateCoupledB (both B3 and B4)

```
P = PW(LN(X))
L = PW_local(cat(DW3(P),DW5(P),DW7(P)))
f = Mamba_forward(flatten(P))
r = reverse(Mamba_reverse(reverse(flatten(P))))
S = PW_state(restore(cat(f,r)))
Lprime = L + DW3(S)
Sprime = S + PW_cross(L)
Y = X + PW_out(cat(Lprime,Sprime))
```

Two independent Mamba-1 mixers, full width32 each, d_state16,d_conv4,expand2.
Full forward/reverse raster sequences, NOT row-column scans, SS2D or arbitrary
channel shuffle. Restoring reverse token order BEFORE combining is essential.
B3/B4 parameters independent. State-path pointwise projection on restored feature
maps is equivalent to the diagram's token-wise projection before restore. Both
coupling equations consume the ORIGINAL L/S simultaneously; neither consumes the
other's already updated feature. Cross-input arrows omitted in compact diagrams
are captured by these equations. Outer X residual always enabled; config requires
b_residual:true. More scan work than original four quarter-width mixers; no
claimed speedup. backend:auto uses CUDA extension if available, otherwise the
existing portable scan; measure actual memory/time on the training GPU.

## C: BidirectionalNeighborhoodC

```
x = PW_fine(fine)
y = PW_deep(resize(deep, fine_grid))
m_yx = LocalAttention(Q(LN(x)),K(LN(y)),V(LN(y)))
m_xy = LocalAttention(Q2(LN2(y)),K2(LN2(x)),V2(LN2(x)))
e = PW_e(cat(x,m_yx)); u = PW_u(cat(y,m_xy))
out = PW_out(cat(e,u))
```

Each direction has independent norms, QKV projections and softmax, single-head
attention over valid 3x3 neighbors with 1/sqrt(width) scaling. Invalid padded
positions masked before softmax. Each branch receives BOTH sources, regardless
of simplified arrows in a conceptual figure. No geometric offsets/warping, no
AFF global/local selector, no extra MLP/DW blocks and no final residual.
This differs from old c_variant:bidirectional_local, which retains original C's
selector and adds branch MLP/local convolutions. Training attention uses activation
checkpointing. All new bilinear resize uses align_corners:false.

## Overall graph and training

- F1(64,88,88) -> new A1 -> original projection/downsample -> guidance44.
- F2(128,44,44) -> new A2 -> original projection -> p2.
- F3/F4 -> original32-channel projections -> new B3/B4 -> p3/p4.
- Original aligned cat+PW -> fused44; new C(guidance,fused) -> final head.
- B3/B4 retain native22/11 auxiliary heads, weights[0.5,0.5].
- Both A inputs remain single-stage features; no cross-stage A input.
- No added losses, supervision maps, random augmentation or learned gamma.
- Same1450 training images,base352,sequential256/352/448,batch16,99epochs,
  AdamW1e-4,seed42,pretrainedPVTv2-B2.

```bash
medsam train-polyp-pvt --config configs/polyp_pvt_slots_three_head_regional_coupled_abc.yaml
```

Start a FRESH training run from encoder initialization, not an old ABC checkpoint.
Prediction requires this same config (checkpoint variant guard already applies).
Independent output: `runs/polyp_pvt_slots_three_head_regional_coupled_abc`.
Original code/configs/checkpoints are preserved. CPU tests use fake encoder and
real candidate modules, not trained predictions; GPU throughput, memory and
accuracy have not been validated. Simultaneous replacement measures the complete
candidate, not separate module contributions. These established building-block
combinations are not certified original; closest-method review remains necessary.
