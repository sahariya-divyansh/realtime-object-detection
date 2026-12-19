# rtdet: real-time object detection and tracking on a CPU

An anchor-free, NMS-free object detector (CenterNet-style, MobileNetV3 backbone) that I trained from ImageNet weights. It is exported to a single ONNX graph, preprocessing and decoding included. On a 4-core CPU it runs at 6.4 ms per frame, and it sits in a threaded video pipeline with a ByteTrack-style multi-object tracker. The deployment path needs no PyTorch.

![tracking demo](assets/demo.gif)

*OpenCV's `vtest.avi` sample, fp32 model at 320 px on a 4-core CPU, tracking on. Colours are track IDs; the FPS counter covers the per-frame work, without the video encoder.*

## Results

All numbers come from this repo's own code on PASCAL VOC 2007 test (4,952 images). The VOC protocol is used: "difficult" objects are ignored and AP is computed at IoU 0.5. The machine is a 4-core x86 CPU.

| model | file | mAP@0.5 | 11-point | p50, 1 thread | p50, 4 threads |
|---|---|---|---|---|---|
| PyTorch, `final.pt` | 12.2 MiB | 56.3 | 55.8 | 40.9 ms | 16.0 ms |
| **ONNX fp32** (default) | 12.5 MiB | **56.3** | **55.8** | **16.1 ms** | **6.4 ms** |
| ONNX int8 (QDQ) | 3.5 MiB | 52.8 | 52.5 | 20.1 ms | 13.4 ms |

Latency comes from `rtdet bench`: one 320×320 image through the whole graph (normalisation, network and box decoding), median of 200 runs after 20 warm-up runs. The CPU is a 4-core Intel Xeon at 2.3 GHz with AVX-512, running onnxruntime 1.32 and PyTorch 2.16. PyTorch and ONNX score the same: the largest score difference in the export parity check was 6.6e-7.

How this compares with the CenterNet paper, which reports ResNet-18 at 384 px with **72.6 mAP**: that model is trained on VOC 2007+2012 trainval (16,551 images) for 70 epochs on GPUs, and evaluated with flip test. This model saw 5,011 images for 24 epochs on a CPU, at 320 px, with no test-time augmentation. That is a much smaller budget, so the two numbers are not directly comparable. The model is 3.1M parameters and 1.4 GFLOPs at 320×320.

Per class (ONNX fp32, all-point AP):

| aeroplane | bicycle | bird | boat | bottle | bus | car | cat | chair | cow |
|---|---|---|---|---|---|---|---|---|---|
| 66.8 | 67.3 | 55.5 | 38.1 | 22.2 | 70.3 | 72.5 | 69.3 | 30.8 | 41.6 |
| **diningtable** | **dog** | **horse** | **motorbike** | **person** | **pottedplant** | **sheep** | **sofa** | **train** | **tvmonitor** |
| 54.0 | 67.5 | 77.6 | 69.7 | 65.5 | 26.0 | 46.2 | 52.5 | 70.8 | 61.4 |

Across classes, AP goes up with object size (correlation 0.65 with each class's median shorter box side at 320 px) and down with crowding (−0.59 with objects per image). Bottle is the worst on both counts. Its shorter side has a median of 25 px at 320 px, about six cells of the stride-4 output, and bottles come in groups. Potted plants, chairs and boats are not small, so size alone does not explain those three.

### The video pipeline

`rtdet run` on `vtest.avi` (768×576, 795 frames) used the fp32 model with onnxruntime on 4 threads, tracking on, writing an MP4:

| stage | p50 | p95 |
|---|---|---|
| letterbox | 0.36 ms | 0.40 ms |
| model | 6.67 ms | 7.39 ms |
| map boxes back | 0.10 ms | 0.14 ms |
| track | 0.67 ms | 0.89 ms |
| draw | 0.40 ms | 0.50 ms |
| encode MP4 | 1.92 ms | 2.69 ms |

Processed as fast as possible, the file runs at **95 FPS end to end**. That includes decoding, which runs on its own thread and overlaps with inference. The model takes two thirds of the frame time; the next biggest cost is the video encoder, not tracking or drawing.

The same file can also be played as a live feed with `--realtime`. The reader then follows the file's 10 FPS clock and keeps only the newest frame, as it does for a camera. In that mode no frame was dropped, and capture-to-display latency was **9.9 ms p50 and 11.3 ms p95**.

### int8: 3.6× smaller, but not faster on this CPU

The int8 model loses 3.5 mAP and is *slower* than fp32: 20 ms against 16 ms on one thread, and 13 ms against 6 ms on four. MobileNetV3 is built from depthwise convolutions with elementwise ops (h-swish, squeeze-excite) between them. With only the convolutions quantised, every boundary between an int8 op and a float op adds a quantise/dequantise pair. The one variant below that also quantises the elementwise ops is the only one faster than fp32, and it loses another 11 points. So fp32 is the default. The int8 export is kept for when file size matters, and for hardware with real int8 throughput.

Getting int8 to this accuracy took a few tries. I compared recipes on 800 VOC07 *val* images. Those images are part of the training set, so the absolute numbers are inflated and only the differences matter. The test set was used once, for the chosen recipe.

| int8 recipe | val mAP | p50, 1 thread |
|---|---|---|
| fp32 reference | 80.3 | 16.0 ms |
| min/max calibration, all convolutions | 50.1 | 22.7 ms |
| **99.999th-percentile calibration, first conv and output convs in float** | **76.0** | **18.3 ms** |
| same, plus elementwise ops quantised | 64.7 | 15.2 ms |

With min/max calibration, a few extreme activations set each tensor's range, so most values end up sharing a handful of the 256 levels. Clipping the range at a high percentile recovers most of that loss. The first convolution sees raw pixels, and the three output convolutions produce the heatmap logits and box sizes directly. Their rounding errors go straight into the detections, so keeping these four layers in float is cheap insurance.

## What is in here

| | |
|---|---|
| **Detector** | MobileNetV3-Large backbone, an FPN-lite neck fusing four levels into one stride-4 map, and depthwise-separable heads for heatmap, size and offset. `models/` |
| **Training** | Penalty-reduced focal loss + L1 size/offset (CenterNet), Gaussian targets, affine augmentation (scale, shift, flip, colour), AdamW with warmup + cosine, bf16 autocast, EMA weights, resumable checkpoints. `engine/train.py`, `data/` |
| **Evaluation** | VOC mAP written from scratch (all-point and 11-point AP, difficult objects ignored), tested against hand-computed cases. `metrics/voc_map.py` |
| **Export** | `torch.export`-based ONNX, opset 18, dynamic batch. The graph takes raw uint8 BGR and returns decoded boxes, scores and classes, with no NMS. Automatic parity check against PyTorch; int8 static quantisation (QDQ, per-channel, calibrated on training images). `export.py` |
| **Runtime** | onnxruntime or PyTorch backends behind one interface; letterboxing; a threaded frame reader that drops stale frames for live sources; per-stage timing (p50/p95). `runtime/` |
| **Tracking** | Kalman filter in SORT's box parametrisation, plus BYTE association: high-confidence detections first, then low-confidence ones to rescue occluded tracks; class-aware, Hungarian matching on IoU. `tracking/` |

## Quick start

```bash
make install          # pip install -e ".[train,dev]"
make data weights     # VOC 2007 + demo video, ImageNet MobileNetV3 weights
make train            # rtdet train --config configs/voc_mbv3_320.yaml
make eval export bench demo
```

Inference only, without PyTorch:

```bash
pip install -e .
rtdet run   --weights models/rtdet_mbv3_320.onnx --source data/vtest.avi --out demo.mp4
rtdet run   --weights models/rtdet_mbv3_320.onnx --source 0 --show            # webcam, drops frames to stay live
rtdet run   --weights models/rtdet_mbv3_320.onnx --source data/vtest.avi --realtime   # play a file like a camera
rtdet bench --weights models/rtdet_mbv3_320.onnx --threads 4
rtdet eval  --weights models/rtdet_mbv3_320.onnx                              # VOC07 test mAP of the ONNX model
```

The ONNX models are in `models/` (see `models/README.md`). Docker: `make docker`; the image is runtime-only.

## Design notes

**Why CenterNet.** One peak per object, found with a 3×3 max-pool, means decoding is a fixed amount of work and needs no NMS. So the whole model, decoder included, exports as one graph, and latency does not depend on how many boxes the threshold lets through. RT-DETR makes the same argument against NMS from the transformer side. YOLO-style heads are more accurate per FLOP today, but they need NMS and anchor or assignment machinery that would have taken the project somewhere else.

**One graph from pixels to boxes.** The exported model takes `uint8` BGR in NHWC layout, exactly what `cv2.VideoCapture` returns, and does normalisation, layout change, inference and decoding inside. The runtime only letterboxes and maps the boxes back. There is no Python-side pre- or post-processing to drift out of sync with training, and the export step fails if ONNX and PyTorch disagree by more than 1e-3 in score or 0.5 px in box position.

**Test set used once.** The training loop evaluates on VOC07 test only after the last epoch; the shipped checkpoint is the final EMA model, not the epoch that scored best on test. Choosing a checkpoint by test mAP would make the reported number optimistic.

**int8.** Static quantisation of the convolutions (QDQ format), with per-channel weights, calibrated on 48 training images with 99.999th-percentile ranges. The first convolution and the three output convolutions stay in float, and so does everything between the convolutions (h-swish, upsampling, the decoder). It is a working export and a negative result: [above](#int8-36-smaller-but-not-faster-on-this-cpu) is why fp32 is the default here.

**Real time is a pipeline property.** `rtdet run` times every stage: preprocess, inference, postprocess, track, render, write. For live sources (a camera, or a file with `--realtime`) the reader keeps only the newest frame, so end-to-end latency stays bounded when inference is slower than the source, and capture-to-display latency is reported. For files every frame is processed, and the reader runs ahead on purpose.

**Tracking.** A detector at 320 px flickers on small and occluded objects. BYTE's second association pass matches tracks against low-score detections (down to 0.1), which keeps identities through partial occlusion without lowering the threshold for starting new tracks.

## Training run

`configs/voc_mbv3_320.yaml`, VOC 2007 train+val (5,011 images), 320×320, batch 32, AdamW lr 1.5e-3, weight decay 1e-3, 300 warmup iterations then cosine, EMA 0.9998, bf16 on CPU. Machine restarts stopped the run twice after five completed epochs. Both times it resumed from `last.pt`; the second time with the schedule shortened from 40 to 24 epochs (`--set train.epochs=24`). The cosine schedule continues from the saved iteration, so the change only steepens the remaining decay. `runs/voc_mbv3_320/metrics.jsonl` (not committed) has every epoch.

| epoch | 1 | 5 | 10 | 15 | 20 | 24 |
|---|---|---|---|---|---|---|
| total loss | 36.35 | 3.04 | 2.38 | 2.06 | 1.77 | 1.67 |
| heatmap (focal) | 33.85 | 2.29 | 1.77 | 1.50 | 1.25 | 1.17 |
| size (L1, weight 0.1) | 21.06 | 4.94 | 3.65 | 3.20 | 2.76 | 2.64 |
| offset (L1) | 0.40 | 0.25 | 0.25 | 0.24 | 0.24 | 0.24 |

An epoch took 10.8 minutes on average, about 8 images/s, so training took 4.3 hours in total. The loss is still going down at the end, so a longer schedule would probably still help.

## Tests

`pytest` runs in about 15 seconds and covers:
- geometry: affine and letterbox round trips, IoU on known values, augmentation moving boxes with the pixels;
- targets: encode → decode recovers the boxes;
- losses: the focal loss rewards confident correct peaks and penalises less near centres;
- VOC AP: duplicates and low IoU are false positives, difficult objects are ignored, 11-point vs all-point;
- tracking: the Kalman filter learns constant velocity; IDs stay stable when two objects pass each other; a low-score detection keeps a track alive; lost tracks are recovered and later removed; one-off false positives never become tracks;
- export: ONNX matches PyTorch, metadata and dynamic batch work;
- pipeline: boxes map back to the frame, a synthetic video is tracked and written, a file played with `--realtime` follows its own frame rate and hands a slow consumer only the newest frame;
- training: a smoke test on a generated dataset, including resume.

CI runs lint, the tests on Python 3.11 and 3.13, and a runtime-only job that installs the package without PyTorch and checks that the deployment path still works.

## Layout

```
src/rtdet/
  models/      backbone (MobileNetV3, ImageNet weights), FPN-lite neck, heads, losses, DeployModel
  data/        VOC loader, affine augmentation, CenterNet targets
  engine/      training loop, evaluation
  metrics/     VOC mAP
  export.py    ONNX export, parity check, int8 quantisation
  runtime/     backends, frame sources, pipeline, rendering, benchmark
  tracking/    Kalman filter, BYTE tracker
configs/       training configs
scripts/       data and weight download, demo GIF
docs/papers.md reading notes: what each paper decided in the code
```

## Limitations and next steps

- Trained on VOC 2007 only. Adding VOC 2012 triples the data and is the obvious next step; COCO would widen the 20 classes.
- No mosaic augmentation and no multi-scale training. Both are cheap wins documented in YOLOv4/YOLOX.
- Small objects suffer at 320 px. The stride-4 output helps, but the input resolution is the limit.
- int8 costs 3.5 mAP and is slower than fp32 here. Quantisation-aware training should recover most of the accuracy. Speed would need fewer float islands in the graph, for example ReLU instead of h-swish, which means a different model.
- The tracker has no appearance model, so identity switches happen when two people cross while fully occluded. A re-ID embedding (DeepSORT-style) is the standard fix.

Reading notes for every paper that shaped the code are in [docs/papers.md](docs/papers.md).
