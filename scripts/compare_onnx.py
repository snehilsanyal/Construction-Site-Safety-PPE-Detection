from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import torch
import onnxruntime as ort

from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression


ROOT = Path(__file__).resolve().parents[1]

PT_PATH = ROOT / "reports/e2/weights/best.pt"
ONNX_PATH = ROOT / "reports/e2/weights/best.onnx"
TEST_PATH = ROOT / "data/ppe/test/images"
OUTPUT_PATH = ROOT / "reports/onnx_comparison"

IMAGE_SIZE = 416
THREADS = 2
WARMUP = 5
CONFIDENCE = 0.25
IOU_THRESHOLD = 0.7
CLASS_COUNT = 8


def load_models():
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)

    pt_model = YOLO(str(PT_PATH)).model
    pt_model = pt_model.cpu().float().eval()
    pt_model.fuse()

    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = 1

    options.execution_mode = (
        ort.ExecutionMode.ORT_SEQUENTIAL
    )

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    onnx_model = ort.InferenceSession(
        str(ONNX_PATH),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    return pt_model, onnx_model


def prepare_image(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read: {image_path}")

    letterbox = LetterBox(
        new_shape=(IMAGE_SIZE, IMAGE_SIZE),
        auto=False
    )

    image = letterbox(image=image)

    # BGR -> RGB.
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # HWC -> CHW.
    image = image.transpose(2, 0, 1)

    image = np.ascontiguousarray(
        image, dtype=np.float32
    )

    image /= 255.0

    # Добавляем размер batch.
    return image[np.newaxis, ...]


def predict_pytorch(model, image):
    tensor = torch.from_numpy(image)

    with torch.inference_mode():
        output = model(tensor)

    if isinstance(output, (tuple, list)):
        output = output[0]

    return output.detach().cpu().numpy()


def predict_onnx(model, image):
    input_name = model.get_inputs()[0].name

    output = model.run(
        None,
        {input_name: image}
    )

    return output[0]


def postprocess(output):
    tensor = torch.from_numpy(output.copy())

    return non_max_suppression(
        tensor,
        conf_thres=CONFIDENCE,
        iou_thres=IOU_THRESHOLD,
        nc=CLASS_COUNT,
        max_det=300
    )[0]


def measure_pipeline(predict, model, image_path):
    start = perf_counter()

    image = prepare_image(image_path)

    inference_start = perf_counter()

    output = predict(model, image)

    inference_end = perf_counter()

    detections = postprocess(output)

    end = perf_counter()

    inference_ms = (
        inference_end - inference_start
    ) * 1000

    total_ms = (end - start) * 1000

    return output, detections, inference_ms, total_ms


def calculate_difference(pt_output, onnx_output):
    if pt_output.shape != onnx_output.shape:
        raise ValueError(
            f"Different shapes: "
            f"{pt_output.shape} and "
            f"{onnx_output.shape}"
        )

    if pt_output.ndim != 3:
        raise ValueError("Unexpected output dimensions")

    if pt_output.shape[1] != 4 + CLASS_COUNT:
        raise ValueError("Unexpected number of channels")

    if not (
        np.isfinite(pt_output).all()
        and np.isfinite(onnx_output).all()
    ):
        raise ValueError("Non-finite model output")

    difference = np.abs(pt_output - onnx_output)

    # Первые четыре канала — координаты рамок.
    box_difference = difference[:, :4, :]

    # Остальные каналы — оценки классов.
    score_difference = difference[:, 4:, :]

    return {
        "mean_absolute_error": float(
            np.mean(difference)
        ),
        "max_absolute_error": float(
            np.max(difference)
        ),
        "box_mae": float(
            np.mean(box_difference)
        ),
        "box_max_error": float(
            np.max(box_difference)
        ),
        "score_mae": float(
            np.mean(score_difference)
        ),
        "score_max_error": float(
            np.max(score_difference)
        ),
        "allclose": bool(
            np.allclose(
                pt_output,
                onnx_output,
                atol=0.001,
                rtol=0.0001
            )
        )
    }


def summarize_speed(values):
    values = np.asarray(values)

    return {
        "mean_ms": float(np.mean(values)),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "min_ms": float(np.min(values)),
        "max_ms": float(np.max(values)),
        "fps": float(1000 / np.mean(values))
    }


def main():
    OUTPUT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    images = sorted(
        path for path in TEST_PATH.iterdir()
        if path.suffix.lower() in (
            ".jpg", ".jpeg", ".png"
        )
    )

    if len(images) != 91:
        raise ValueError(
            f"Expected 91 images, found {len(images)}"
        )

    pt_model, onnx_model = load_models()

    print("Test images:", len(images))
    print("CPU threads:", THREADS)
    print("PyTorch version:", torch.__version__)
    print("ONNX Runtime version:", ort.__version__)
    print("ONNX providers:", onnx_model.get_providers())

    print("\nWarmup...")

    for path in images[:WARMUP]:
        measure_pipeline(
            predict_pytorch, pt_model, path
        )

        measure_pipeline(
            predict_onnx, onnx_model, path
        )

    rows = []

    for index, path in enumerate(images, start=1):

        # Чередуем порядок запуска моделей.
        if index % 2 == 1:
            pt_result = measure_pipeline(
                predict_pytorch, pt_model, path
            )

            onnx_result = measure_pipeline(
                predict_onnx, onnx_model, path
            )

        else:
            onnx_result = measure_pipeline(
                predict_onnx, onnx_model, path
            )

            pt_result = measure_pipeline(
                predict_pytorch, pt_model, path
            )

        pt_output, pt_boxes, pt_inference, pt_total = (
            pt_result
        )

        onnx_output, onnx_boxes, onnx_inference, onnx_total = (
            onnx_result
        )

        difference = calculate_difference(
            pt_output,
            onnx_output
        )

        row = {
            "image": path.name,
            "pt_inference_ms": pt_inference,
            "onnx_inference_ms": onnx_inference,
            "pt_total_ms": pt_total,
            "onnx_total_ms": onnx_total,
            "pt_detections": len(pt_boxes),
            "onnx_detections": len(onnx_boxes),
            **difference
        }

        rows.append(row)

        print(
            f"[{index}/{len(images)}] "
            f"{path.name}: "
            f"PT={pt_total:.2f} ms, "
            f"ONNX={onnx_total:.2f} ms"
        )

    results = pd.DataFrame(rows)

    results.to_csv(
        OUTPUT_PATH / "per_image.csv",
        index=False
    )

    speed_rows = []

    for model_name, prefix in [
        ("PyTorch", "pt"),
        ("ONNX", "onnx")
    ]:
        for stage in ["inference", "total"]:
            values = results[
                f"{prefix}_{stage}_ms"
            ]

            speed_rows.append({
                "model": model_name,
                "stage": stage,
                **summarize_speed(values)
            })

    speed = pd.DataFrame(speed_rows)

    speed.to_csv(
        OUTPUT_PATH / "performance.csv",
        index=False
    )

    numerical = {
        "images": len(results),
        "mean_absolute_error": results[
            "mean_absolute_error"
        ].mean(),
        "max_absolute_error": results[
            "max_absolute_error"
        ].max(),
        "box_mae": results["box_mae"].mean(),
        "box_max_error": results["box_max_error"].max(),
        "score_mae": results["score_mae"].mean(),
        "score_max_error": results[
            "score_max_error"
        ].max(),
        "allclose_images": results["allclose"].sum(),
        "pt_detections": results["pt_detections"].sum(),
        "onnx_detections": results[
            "onnx_detections"
        ].sum(),
        "same_detection_count_images": (
            results["pt_detections"]
            == results["onnx_detections"]
        ).sum()
    }

    numerical = pd.DataFrame([numerical])

    numerical.to_csv(
        OUTPUT_PATH / "numerical_difference.csv",
        index=False
    )

    pt_mean = results["pt_total_ms"].mean()
    onnx_mean = results["onnx_total_ms"].mean()

    speedup = pt_mean / onnx_mean
    reduction = (1 - onnx_mean / pt_mean) * 100

    print("\nPERFORMANCE")
    print(speed.to_string(index=False))

    print("\nNUMERICAL DIFFERENCE")
    print(numerical.T.to_string(header=False))

    print(f"\nSpeedup: {speedup:.3f}x")
    print(f"Latency reduction: {reduction:.2f}%")

    print("\nOutput shape:", pt_output.shape)
    print("Results saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()