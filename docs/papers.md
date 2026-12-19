# Reading notes

These are the papers I read before writing this repo, with the details that decided something in the code. Numbers are quoted from the papers. Where I chose differently, I say so.

## Detector

**Objects as Points (CenterNet)**, Zhou, Wang, Krähenbühl, 2019. [arXiv:1904.07850](https://arxiv.org/abs/1904.07850)
The design this repo implements. An object is the peak of a class heatmap at stride 4, plus a regressed size and a sub-pixel offset at that peak.
- Heatmap loss: the CornerNet penalty-reduced focal loss with α = 2, β = 4. Size loss L1 with λ_size = 0.1; offset loss L1 with λ_off = 1. I use the same values.
- Decoding: the 100 strongest peaks that are local maxima in a 3×3 window. The paper notes this replaces NMS, and the max-pool is cheap. I kept this exactly. It is why the exported ONNX graph has no NMS.
- Heads: 3×3 conv (256 channels) → ReLU → 1×1 conv. **I use a depthwise-separable 3×3 at 64 channels instead**, because the heads run at stride 4 and dominate the cost of a small model.
- Pascal VOC: trained on VOC07+12 trainval (16,551 images) for 70 epochs at batch 32. The paper reports ResNet-18 at 384 px with 72.6 mAP at 142 FPS, ResNet-18 at 512 px with 75.7, and DLA-34 at 384 px with 79.3 (all with flip test, on a Titan Xp). My run is much smaller (VOC07 only, 5,011 images, 320 px, no flip test, CPU). It is a reference point, not a like-for-like comparison.

**CornerNet**, Law & Deng, 2018. [arXiv:1808.01244](https://arxiv.org/abs/1808.01244)
Source of the penalty-reduced focal loss and the Gaussian target.
- The radius is chosen so that a box with corners inside it still has IoU ≥ t with the ground truth. The Gaussian uses σ = radius / 3.
- CenterNet's reference code reuses this radius formula, quirks included, with min_overlap = 0.7. I kept that code path, so my targets match the published models, and documented it in `targets.py`.

**Focal Loss for Dense Object Detection (RetinaNet)**, Lin et al., 2017. [arXiv:1708.02002](https://arxiv.org/abs/1708.02002)
- FL(p_t) = −(1 − p_t)^γ log p_t, with γ = 2 best in their ablation.
- The final classification bias is initialised so that the prior is π = 0.01. Without that, the loss explodes in the first iterations. I initialise the heatmap bias the same way, with the prior of 0.1 that the CenterNet code uses.

**Feature Pyramid Networks (FPN)**, Lin et al., 2017. [arXiv:1612.03144](https://arxiv.org/abs/1612.03144)
- Lateral 1×1 convs plus a top-down pathway (upsample and add), C2–C5 at strides 4–32.
- My neck is this, cut down: 96 channels, nearest upsampling, and depthwise-separable smoothing. Only the stride-4 level is kept, because CenterNet predicts at one scale.

**FCOS**, Tian et al., 2019. [arXiv:1904.01355](https://arxiv.org/abs/1904.01355)
- An anchor-free alternative that predicts (l, t, r, b) at every location inside a box, with a centre-ness branch, sqrt(min(l,r)/max(l,r) · min(t,b)/max(t,b)), to down-weight off-centre predictions.
- I went with CenterNet because one peak per object makes decoding NMS-free. FCOS still needs NMS.

**You Only Look Once (YOLO v1)**, Redmon et al., 2016. [arXiv:1506.02640](https://arxiv.org/abs/1506.02640)
The paper that made "real-time" a design target: 45 FPS for the base model, and 155 FPS for Fast YOLO.

**YOLOv4**, Bochkovskiy et al., 2020. [arXiv:2004.10934](https://arxiv.org/abs/2004.10934)
- Introduces the "bag of freebies" (training-only improvements such as data augmentation, Mosaic and CIoU loss) and the "bag of specials" (cheap inference-time modules).
- 43.5% AP on COCO at ~65 FPS on a V100.
- My augmentation is the cheap subset: random scale and translate, flip and colour jitter, all done as one affine warp. Mosaic is the obvious next step.

**YOLOX**, Ge et al., 2021. [arXiv:2107.08430](https://arxiv.org/abs/2107.08430)
- Decoupled head plus SimOTA label assignment.
- YOLOX-Nano reaches 25.3 AP with 0.91M parameters and 1.08 GFLOPs.
- Useful for calibrating expectations on what a sub-1-GFLOP detector can do.

**Generalized IoU**, Rezatofighi et al., 2019. [arXiv:1902.09630](https://arxiv.org/abs/1902.09630)
- GIoU = IoU − |C \ (A ∪ B)| / |C|, where C is the smallest enclosing box. It gives a gradient even when boxes do not overlap.
- Not used: CenterNet regresses width and height at the centre, where L1 works.

**RT-DETR**, Zhao et al., 2023. [arXiv:2304.08069](https://arxiv.org/abs/2304.08069)
- Argues that NMS makes YOLO latency input-dependent and hyperparameter-sensitive. For YOLOv8 on COCO, the NMS time varies from 1.06 to 2.46 ms with the confidence and IoU thresholds, and AP moves with them.
- RT-DETR-R50 reaches 53.1% AP at 108 FPS on a T4.
- Same motivation as my choice of a peak-based decoder, reached from the transformer side.

**Searching for MobileNetV3**, Howard et al., 2019. [arXiv:1905.02244](https://arxiv.org/abs/1905.02244)
- The backbone. MobileNetV3-Large 1.0 reaches 75.2% ImageNet top-1 at 219M MAdds.
- h-swish replaces swish because it is cheaper and quantisation-friendly, which matters for the int8 export here.
- For SSDLite on COCO, the paper takes C4 from the expansion layer of the 13th bottleneck and C5 before pooling. I take my four feature levels after blocks 3, 6, 12 and 16 (strides 4, 8, 16 and 32).

## Tracking

**Simple Online and Realtime Tracking (SORT)**, Bewley et al., 2016. [arXiv:1602.00763](https://arxiv.org/abs/1602.00763)
- State x = [u, v, s, r, u̇, v̇, ṡ], where s is the area and the aspect ratio r is assumed constant; a constant-velocity Kalman filter; Hungarian matching on IoU with a minimum IoU; new tracks go through a probation period.
- Runs at 260 Hz.
- `tracking/kalman.py` uses this state and the reference implementation's noise settings.

**ByteTrack**, Zhang et al., 2022. [arXiv:2110.06864](https://arxiv.org/abs/2110.06864)
- Associate the high-score boxes first (τ = 0.6 in the paper, IoU < 0.2 rejected). Then associate the remaining tracks with the low-score boxes, on IoU only. Low-score boxes that match nothing are dropped as background. Lost tracks are kept for 30 frames.
- 80.3 MOTA, 77.3 IDF1 on MOT17 test at 30 FPS.
- `tracking/byte_tracker.py` implements this algorithm. Its docstring lists the three places where it deliberately differs.
