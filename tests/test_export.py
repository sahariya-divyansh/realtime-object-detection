import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from rtdet.config import VOC_CLASSES, ModelConfig  # noqa: E402
from rtdet.export import check_parity, export_module  # noqa: E402
from rtdet.models.detector import CenterNet, DeployModel  # noqa: E402
from rtdet.runtime.backends import OnnxBackend  # noqa: E402


@pytest.fixture(scope="module")
def deploy():
    torch.manual_seed(0)
    model = CenterNet(ModelConfig(input_size=128))
    # A freshly initialised heatmap head outputs ~0.1 everywhere; spread the scores out so the
    # comparison is about real rankings, not ties.
    torch.nn.init.normal_(model.heatmap[-1].weight, std=0.5)
    return DeployModel(model).eval()


@pytest.fixture(scope="module")
def onnx_path(deploy, tmp_path_factory):
    return export_module(
        deploy, 128, tmp_path_factory.mktemp("onnx") / "m.onnx", VOC_CLASSES, metadata={"source": "test"}
    )


def test_onnx_matches_pytorch(deploy, onnx_path, rng):
    images = rng.integers(0, 256, (3, 128, 128, 3), dtype=np.uint8)
    parity = check_parity(deploy, onnx_path, images)
    assert parity["detections_checked"] > 50
    assert parity["max_score_diff"] < 1e-4
    assert parity["max_box_diff_px"] < 1e-2


def test_onnx_backend_reads_metadata_and_dynamic_batch(onnx_path, rng):
    backend = OnnxBackend(onnx_path, threads=1)
    assert backend.input_size == 128
    assert backend.class_names == VOC_CLASSES
    for batch in (1, 4):
        boxes, scores, classes = backend.infer(rng.integers(0, 256, (batch, 128, 128, 3), dtype=np.uint8))
        assert boxes.shape == (batch, 100, 4) and scores.shape == (batch, 100) and classes.shape == (batch, 100)
        assert np.all(np.diff(scores, axis=1) <= 0)  # top-K comes out sorted
        assert classes.min() >= 0 and classes.max() < 20
