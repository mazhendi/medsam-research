# Directional spatial-gate A (candidate)

Config: `configs/polyp_pvt_slots_three_head_directional_spatial_a.yaml`.
Replaces only the spatial subbranch in BOTH A1 and A2 of the original three-head
model. Single-stage inputs F1/F2, independent parameters. Original context branch,
B3/B4, original C, aligned fusion, three heads and losses are retained.

## Exact graph

```
P = PW_input(X)
T = DW3(P)
G = sigmoid(PW_gate(DW1x5(T) + DW5x1(T)))
Fs = P * G
Fc = P * DW3_context(DW3(P) + DW5(P) + DW7(P))
Y = PW_fuse(cat(Fs,Fc))
```

Horizontal/vertical convolutions are parallel independent depthwise operators,
not sequential. They preserve channels/resolution with padding(0,2)/(2,0).
Use sum, not average/concat, before the original spatial pointwise projection.
No added normalization, intermediate activation, FFN, learned scale, attention
or residual. Right context branch has no sigmoid. No outer X residual.
Implementation subclasses original SpatialContextA and retains its forward and
all non-spatial layers. This variant is NOT the earlier `directional_context`
attention module, nor `adaptive_scale`, and does not use the new ABC trio.

## Run

```bash
medsam train-polyp-pvt --config configs/polyp_pvt_slots_three_head_directional_spatial_a.yaml
```

Fresh training from the same pretrained PVT encoder; do not resume an old A
checkpoint. Predict with this same configuration. Separate run directory:
`runs/polyp_pvt_slots_three_head_directional_spatial_a`.
Original config/code/results remain available and unchanged.

Training retained: 1450 images,base352,sequential256/352/448,batch16,99epochs,
AdamW1e-4,seed42,no augmentation,aux weights[0.5,0.5].

Hypothesis: directional neighborhood processing supplies continuity information
to spatial gating. Folds also have directional structure, so this does not
inherently distinguish lesion boundaries from background or guarantee gains.
Strip/decomposed convolutions are established ideas; this is a targeted variant,
not a certified independently novel module. GPU memory,time and segmentation
quality have not been validated in this environment.
