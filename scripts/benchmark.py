import argparse
import os
import gc
import threading
import time
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import psutil
import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]

def measure_performance(model, images, imgsz):

    for path in images[:5]:
        image = cv2.imread(str(path))

        model.predict(
            image,
            imgsz=imgsz,
            conf=0.25,
            iou=0.7,
            device="cpu",
            verbose=False
        )

    durations = []

    for path in images:
        start = perf_counter()

        image = cv2.imread(str(path))

        model.predict(
            image,
            imgsz=imgsz,
            conf=0.25,
            iou=0.7,
            device="cpu",
            verbose=False
        )

        elapsed = perf_counter() - start
        durations.append(elapsed * 1000)

    return {
        "images": len(durations),
        "mean_ms": np.mean(durations),
        "median_ms": np.median(durations),
        "p95_ms": np.percentile(durations, 95),
        "min_ms": np.min(durations),
        "max_ms": np.max(durations),
        "fps": 1000 / np.mean(durations)
    }

def measure_memory(weights, images, imgsz):
    gc.collect()

    process = psutil.Process(os.getpid())

    def memory_mb():
        return process.memory_info().rss / 1024**2

    before = memory_mb()

    model = YOLO(str(weights))

    after_loading = memory_mb()

    samples = [after_loading]
    stop = threading.Event()

    def monitor():
        while not stop.is_set():
            samples.append(memory_mb())
            time.sleep(0.01)

    thread = threading.Thread(target=monitor)
    thread.start()

    try:
        for path in images:
            image = cv2.imread(str(path))

            model.predict(
                image,
                imgsz=imgsz,
                conf=0.25,
                iou=0.7,
                device="cpu",
                verbose=False
            )
    finally:
        stop.set()
        thread.join()

    peak = max(samples)

    return {
        "before_mb": before,
        "loaded_mb": after_loading,
        "peak_mb": peak,
        "increase_mb": peak - before
    }

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment",
        choices=["e1", "e2"],
        required=True
    )

    args = parser.parse_args()
    experiment = args.experiment

    config_path = ROOT / "configs" / f"{experiment}.yaml"

    with open(config_path, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    weights = (
        ROOT / "reports" / experiment /
        "weights" / "best.pt"
    )

    images = sorted(
        (ROOT / "data/ppe/test/images").glob("*.jpg")
    )

    if not images:
        raise ValueError("Test images not found")

    memory = measure_memory(
        weights,
        images,
        config["imgsz"]
    )

    model = YOLO(str(weights))

    performance = measure_performance(
        model,
        images,
        config["imgsz"]
    )

    output_dir = ROOT / "runs" / "benchmark" / experiment
    output_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([performance]).to_csv(
        output_dir / "performance.csv",
        index=False
    )

    pd.DataFrame([memory]).to_csv(
        output_dir / "memory.csv",
        index=False
    )

    print("Performance:")
    print(pd.DataFrame([performance]).round(2))

    print("\nMemory:")
    print(pd.DataFrame([memory]).round(2))


if __name__ == "__main__":
    main()

    