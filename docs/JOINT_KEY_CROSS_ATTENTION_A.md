# Joint-key cross-attention A

Candidate based on the previously evaluated single-deep-value A, not dual-value A.
Only adds shallow keys: K = (Kx + Kg) / sqrt(2). No shallow V or G skip.

## Exact graph

```
Nx = LN(X)
Q = DW3(PWq(Nx)); Kx = PWx(Nx)
P = PW(G)
H = LN(resize(PW(cat(DW3(P), DW5(P), DW7(P)))))
Kg = PWk(H); Vg = PWv(H)
K = (Kx + Kg) / sqrt(2)
W[i,j] = softmax_j(Q[i] dot K[j] / sqrt(head_dim))
Y[i] = X[i] + PWout(sum_j W[i,j] Vg[j])
```

The equivalent score is (Q dot Kx + Q dot Kg) / sqrt(2 * head_dim).
The sqrt(2) is a fixed heuristic scaling, not learned and not a guarantee of
unit variance (the two key sources may be correlated). There is one softmax
and one deep-value aggregation per head over valid centered 5x5 neighbors.

A1: raw X=F1(64), G=F2(128), width32. A2: raw X=F2(128), G=F3(320), width64.
Both replaced together with independent parameters and 4 heads each. New A
uses channel-wise LN per spatial position, bilinear align_corners=False,
FP32 softmax for half/bfloat16, and activation checkpointing for training.
Original B/C, aligned fusion, three heads and aux weights [0.5,0.5] unchanged.
`a_residual:false` disables the legacy wrapper; intrinsic X residual remains.

## Run

```bash
medsam train-polyp-pvt --config configs/polyp_pvt_slots_three_head_joint_key_a.yaml
```

Independent output: `runs/polyp_pvt_slots_three_head_joint_key_a`.
1450 training images, base352, sequential256/352/448, batch16,99epochs,
AdamW1e-4 and no random augmentation, matching the single-V A settings.
Start fresh from the pretrained PVT encoder; do not resume earlier A weights.
Predict with this same config. All old classes/configs/checkpoints are retained.

Hypothesis: shallow keys provide local appearance matching while deep keys
provide context, with content still drawn exclusively from deep V. Neither
Kvasir preservation nor overall improvement is established. GPU memory,
throughput and accuracy have not been measured in this environment.
