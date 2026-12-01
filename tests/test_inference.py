from pathlib import Path

import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]


def test_inference_result():

    weights = ROOT / "reports/e2/weights/best.pt"

    images = sorted(
        (ROOT / "data/ppe/test/images").glob("*.jpg")
    )

    assert weights.is_file()
    assert images

    model = YOLO(str(weights))

    results = model.predict(
        source=str(images[0]),
        imgsz=416,
        conf=0.25,
        iou=0.7,
        device="cpu",
        verbose=False
    )

    assert len(results) == 1

    result = results[0]

    assert result.boxes is not None

    coordinates = result.boxes.xyxy.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()
    confidence = result.boxes.conf.cpu().numpy()

    assert coordinates.ndim == 2
    assert coordinates.shape[1] == 4

    assert len(coordinates) == len(classes)
    assert len(classes) == len(confidence)

    assert np.all(np.isfinite(coordinates))
    assert np.all(np.isfinite(classes))
    assert np.all(np.isfinite(confidence))

    assert np.all(classes == classes.astype(int))
    assert np.all(classes >= 0)
    assert np.all(classes < 8)

    assert np.all(confidence >= 0)
    assert np.all(confidence <= 1)

    height, width = result.orig_shape

    assert np.all(coordinates[:, 0] >= 0)
    assert np.all(coordinates[:, 1] >= 0)

    assert np.all(coordinates[:, 2] <= width)
    assert np.all(coordinates[:, 3] <= height)

    assert np.all(coordinates[:, 0] <= coordinates[:, 2])
    assert np.all(coordinates[:, 1] <= coordinates[:, 3])
    