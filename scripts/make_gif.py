"""Turn a rendered demo video into a small GIF for the README.

    python scripts/make_gif.py assets/demo.avi assets/demo.gif --width 480 --every 2 --seconds 12

Needs Pillow (not a runtime dependency).
"""

from __future__ import annotations

import argparse

import cv2
from PIL import Image


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("out")
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--every", type=int, default=2, help="keep every n-th frame")
    p.add_argument("--start", type=float, default=0.0, help="seconds")
    p.add_argument("--seconds", type=float, default=12.0)
    args = p.parse_args()

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.start * fps))
    frames, i = [], 0
    while len(frames) * args.every < args.seconds * fps:
        ok, frame = cap.read()
        if not ok:
            break
        if i % args.every == 0:
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (args.width, round(h * args.width / w)), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        i += 1
    if not frames:
        raise SystemExit(f"no frames read from {args.video}")
    palette = frames[0].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=round(1000 * args.every / fps), loop=0)
    print(f"{args.out}: {len(frames)} frames")


if __name__ == "__main__":
    main()
