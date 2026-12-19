#!/usr/bin/env bash
# Download PASCAL VOC 2007 (COCO-style JSON, as packaged by fast.ai) and a demo video.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data

if [ ! -d data/pascal_2007 ]; then
  echo "downloading PASCAL VOC 2007 (~900 MB)"
  curl -L --fail https://s3.amazonaws.com/fast-ai-imagelocal/pascal_2007.tgz | tar -xz -C data
fi

if [ ! -f data/vtest.avi ]; then
  echo "downloading the OpenCV pedestrian sample video"
  curl -L --fail -o data/vtest.avi https://raw.githubusercontent.com/opencv/opencv/master/samples/data/vtest.avi
fi
echo "data ready in ./data"
