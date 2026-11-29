# Interleaved multiscale Mamba B with cross-attention A

Config: `configs/polyp_pvt_slots_three_head_cross_a_interleaved_b.yaml`.
A1/A2 are the evaluated single-deep-K/V MultiscaleCrossAttentionA, NOT joint-key
or dual-value A. Original ChannelSpatialC and three-head aligned fusion retained.
B3 and B4 both use the new InterleavedMultiscaleB with independent parameters.

## Exact B

```
P = PW(LN(X))
U,V = split_channels(P)
L = PWleft(cat(DW1(U), DW3(U)))
R = PWright(cat(DW5(V), DW7(V)))
T1,T2 = split_channels(channel_shuffle(cat(L,R), groups=2))
O1 = restore(Mamba1(flatten(T1)))
O2 = restore(Mamba2(flatten(T2)))
Y = X + PWout(cat(O1,O2))
```

Width C=32, each half has 16 channels. Each branch concatenates 32 channels,
projects to 16, then shuffle interleaves L/R channels. Each shuffled output
contains 8 channels from L and 8 from R; spatial locations are never shuffled.
Mamba1 and Mamba2 have independent parameters and forward raster scan, not
SS2D/bidirectional scan. Mamba d_state=16,d_conv=4,expand=2,backend=auto.
No extra LayerNorm before each Mamba beyond the shown input LN, no cross-group
progressive addition, no read-write conditioning, no extra losses/gates/scales.
Outer B residual is enabled. Input/output interfaces remain 32 channels.

## Run

```bash
medsam train-polyp-pvt --config configs/polyp_pvt_slots_three_head_cross_a_interleaved_b.yaml
```

Start fresh from pretrained PVT encoder, not an old decoder checkpoint.
Original 1450 images, base352, sequential256/352/448, batch16,99epochs,
AdamW1e-4,no augmentation,auxiliary weights[0.5,0.5] retained.
Independent directory: `runs/polyp_pvt_slots_three_head_cross_a_interleaved_b`.
Use this same config for prediction. Original code/configs remain unchanged.
Compare against the already evaluated cross-attention-A + original-B model;
this isolates replacing B (including its new outer residual). GPU training,
memory and accuracy have not been measured here. Architectural symmetry does
not establish novelty or performance; related-work comparison is still needed.
