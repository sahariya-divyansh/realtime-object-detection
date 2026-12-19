# Runtime image: onnxruntime + OpenCV, no PyTorch (~250 MB instead of several GB).
# Train and export on a dev machine; ship the .onnx file.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY models ./models

ENTRYPOINT ["rtdet"]
CMD ["bench", "--weights", "models/rtdet_mbv3_320.onnx"]
