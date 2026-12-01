from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import yaml
import torch

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/onnx_comparison"


def main():
    torch.set_num_threads(2)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    config_path = ROOT / "configs/ppe.yaml"

    with open(config_path, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    config["path"] = str(
        (config_path.parent / config["path"]).resolve()
    )

    models = {
        "PyTorch": ROOT / "reports/e2/weights/best.pt",
        "ONNX": ROOT / "reports/e2/weights/best.onnx"
    }

    rows = []

    with TemporaryDirectory() as temp_dir:
        dataset_yaml = Path(temp_dir) / "ppe.yaml"

        with open(dataset_yaml, "w", encoding="utf-8") as file:
            yaml.safe_dump(config, file)

        for name, path in models.items():
            model = YOLO(str(path), task="detect")

            metrics = model.val(
                data=str(dataset_yaml),
                split="test",
                imgsz=416,
                batch=1,
                device="cpu",
                workers=0,
                rect=False,
                conf=0.001,
                iou=0.7,
                half=False,
                plots=True,
                project=str(OUTPUT),
                name=name.lower(),
                exist_ok=True
            )

            rows.append({
                "model": name,
                "precision": float(metrics.box.mp),
                "recall": float(metrics.box.mr),
                "map50": float(metrics.box.map50),
                "map50_95": float(metrics.box.map),
                "size_mib": path.stat().st_size / 1024 ** 2
            })

    results = pd.DataFrame(rows)

    results.to_csv(
        OUTPUT / "quality.csv",
        index=False
    )

    print("\nQUALITY COMPARISON")
    print(results.to_string(index=False))

    print("\nONNX - PyTorch:")

    for metric in [
        "precision",
        "recall",
        "map50",
        "map50_95"
    ]:
        difference = (
            results.loc[1, metric]
            - results.loc[0, metric]
        )

        print(f"{metric}: {difference:.8f}")


if __name__ == "__main__":
    main()