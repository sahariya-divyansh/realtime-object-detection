# Models

| file | precision | size | VOC07 test mAP@0.5 |
|---|---|---|---|
| `rtdet_mbv3_320.onnx` | fp32 (default) | 12.5 MiB | 56.3 |
| `rtdet_mbv3_320_int8.onnx` | int8 convolutions (QDQ); first and output convs in float | 3.5 MiB | 52.8 |

Both come from `runs/voc_mbv3_320/final.pt` (EMA weights after the last epoch) via `make export`. Use the fp32 file unless size matters: on the x86 CPU this was measured on, int8 is slower as well as less accurate (see the main README).

**Input** `images`: `uint8`, shape `(batch, 320, 320, 3)`, BGR, letterboxed (aspect-preserving resize, centred, padded with 114). This is a raw OpenCV frame after `letterbox()`; normalisation happens inside the graph.

**Outputs**, all in network-input pixels, top 100 peaks per image, sorted by score, no NMS needed:
- `boxes` `float32 (batch, 100, 4)`: x1, y1, x2, y2
- `scores` `float32 (batch, 100)`
- `classes` `int64 (batch, 100)`: index into the `class_names` metadata entry

**Metadata** (`onnx` metadata props, read by `rtdet` and by the visual search engine): `class_names`, `input_size`, `input_format`, `outputs`, `architecture`, `source`, `epoch`, `voc07_test_map50`, and `quantization` for the int8 file.

Any ONNX runtime works. With onnxruntime:

```python
import cv2
import onnxruntime as ort

from rtdet.geometry import invert_affine, letterbox_matrix, transform_boxes, warp

sess = ort.InferenceSession("models/rtdet_mbv3_320.onnx")
frame = cv2.imread("street.jpg")
m = letterbox_matrix(*frame.shape[:2], 320)
boxes, scores, classes = sess.run(None, {"images": warp(frame, m, 320)[None]})
keep = scores[0] > 0.35
boxes_in_frame = transform_boxes(boxes[0][keep], invert_affine(m))
```
