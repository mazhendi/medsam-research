# Adaptive scale mixing A + local FFN

Run with `configs/polyp_pvt_slots_three_head_adaptive_scale_a.yaml`.
Both A1 (64 channels, F1) and A2 (128 channels, F2) are replaced independently.
Original B3/B4, ChannelSpatialC, aligned fusion and three heads are unchanged.

Exact computation:

```
P = PW(LN(X))
Fs = DW3_dilation_s(P), s in {1,2,3}
a = softmax_scale(PW_selector(cat(F1,F2,F3)))
Z = X + PW_out(sum_s a_s * Fs)
Y = Z + PW_down(GELU(DW3(PW_up(LN(Z)))))
```

Selector produces Bx3xHxW weights shared across channels. The three feature
branches are independent: no cross-branch summation until weighted fusion.
Padding equals dilation, keeping the same grid. FFN expansion r=2. Channel LN
is applied at each spatial position. No gamma, extra supervision or gate.
Two intrinsic residuals remain despite legacy `a_residual:false` (no wrapper).

Training: 1450 images, base352, sequential256/352/448, batch16,99epochs,
AdamW1e-4, auxiliary weights[0.5,0.5], no augmentation. Fresh pretrained encoder
initialization, not resume of an old A. Prediction uses same config. Independent
run directory `runs/polyp_pvt_slots_three_head_adaptive_scale_a`. Original
classes/configs/results preserved. GPU performance has not been measured.

## Related-work and novelty limits

Adaptive multiscale soft selection is established (Selective Kernel Networks,
CVPR2019). This candidate uses per-position, channel-shared scale weights,
dilated depthwise branches and a local FFN; these differences alone do not
establish strong independent novelty. It is a candidate for controlled tests.

Original C uses projected two-source concatenation -> Conv3/BN/ReLU -> global
Bx2xCx1x1 logits plus local Bx2x1xHxW logits -> source softmax -> weighted sum
-> output PW. This is not exactly standard AFF/MS-CAM, but is closely related
to its global+local attentional fusion principle (WACV2021). Two-source softmax
is sigmoid of the logit difference, not a fundamentally new selection rule.
C should be described with appropriate related-work attribution rather than
claimed to be entirely unprecedented. This is a focused comparison, not an
exhaustive novelty search.

References:
- https://openaccess.thecvf.com/content_CVPR_2019/html/Li_Selective_Kernel_Networks_CVPR_2019_paper.html
- https://arxiv.org/html/2009.14082
