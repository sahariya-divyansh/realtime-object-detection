CONFIG  ?= configs/voc_mbv3_320.yaml
RUN     ?= runs/voc_mbv3_320
MODEL   ?= models/rtdet_mbv3_320.onnx
MODEL8  ?= models/rtdet_mbv3_320_int8.onnx
VIDEO   ?= data/vtest.avi

.PHONY: install data weights train eval export bench demo test lint format docker

install:          ## dev install with training extras
	pip install -e ".[train,dev]"

data:             ## PASCAL VOC 2007 + demo video into ./data
	./scripts/fetch_data.sh

weights:          ## ImageNet MobileNetV3-Large backbone weights into ./weights
	python scripts/fetch_weights.py

train:
	rtdet train --config $(CONFIG)

eval:
	rtdet eval --weights $(RUN)/final.pt --json $(RUN)/eval_test.json

export:
	rtdet export --weights $(RUN)/final.pt --out $(MODEL) --int8

bench:
	rtdet bench --weights $(MODEL) --threads 4
	rtdet bench --weights $(MODEL8) --threads 4

demo:
	rtdet run --weights $(MODEL) --source $(VIDEO) --out assets/demo.mp4

test:
	pytest -q

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

docker:
	docker build -t rtdet .
