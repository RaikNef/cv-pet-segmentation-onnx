from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch
from train import IMG_SIZE, NUM_CLASSES, TimmUNet

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"


def test_onnx_fp32_numerical_parity():
    model = TimmUNet(encoder_name="resnet34", num_classes=NUM_CLASSES, pretrained=False).eval()
    model.load_state_dict(torch.load(ARTIFACTS / "unet_resnet34.pt", map_location="cpu", weights_only=True))
    sess = ort.InferenceSession(str(ARTIFACTS / "unet_resnet34_fp32.onnx"), providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 3, IMG_SIZE, IMG_SIZE)).astype(np.float32)
    with torch.no_grad():
        pt_logits = model(torch.from_numpy(x)).numpy()
    ort_logits = sess.run(["logits"], {"image": x})[0]

    assert pt_logits.shape == ort_logits.shape == (1, NUM_CLASSES, IMG_SIZE, IMG_SIZE)
    assert float(np.max(np.abs(pt_logits - ort_logits))) < 1e-4


def test_onnx_int8_runs_and_outputs_valid_classes():
    sess = ort.InferenceSession(str(ARTIFACTS / "unet_resnet34_int8.onnx"), providers=["CPUExecutionProvider"])
    x = np.zeros((2, 3, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    logits = sess.run(["logits"], {"image": x})[0]
    assert logits.shape == (2, NUM_CLASSES, IMG_SIZE, IMG_SIZE)
    preds = logits.argmax(axis=1)
    assert set(np.unique(preds)).issubset({0, 1, 2})
