from pathlib import Path

import numpy as np
import onnx

from scripts.compare_onnx import (
    load_models,
    prepare_image,
    predict_pytorch,
    predict_onnx,
    postprocess
)


ROOT = Path(__file__).resolve().parents[1]

ONNX_PATH = ROOT / "reports/e2/weights/best.onnx"
TEST_PATH = ROOT / "data/ppe/test/images"


def test_onnx_structure():
    model = onnx.load(str(ONNX_PATH))
    onnx.checker.check_model(model)


def test_onnx_numerical_equivalence():
    images = sorted(
        path for path in TEST_PATH.iterdir()
        if path.suffix.lower() in (
            ".jpg", ".jpeg", ".png"
        )
    )

    assert len(images) == 91

    image = prepare_image(images[0])

    pt_model, onnx_model = load_models()

    pt_output = predict_pytorch(pt_model, image)
    onnx_output = predict_onnx(onnx_model, image)

    assert pt_output.shape == onnx_output.shape

    assert np.isfinite(onnx_output).all()

    assert np.allclose(
        pt_output,
        onnx_output,
        atol=0.001,
        rtol=0.0001
    )

    pt_boxes = postprocess(pt_output).numpy()
    onnx_boxes = postprocess(onnx_output).numpy()

    assert pt_boxes.shape == onnx_boxes.shape

    assert np.allclose(
        pt_boxes,
        onnx_boxes,
        atol=0.001,
        rtol=0.0001
    )