import argparse
from pathlib import Path
import tempfile

import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]


def evaluate(experiment, split):
    config_path = ROOT / "configs" / f"{experiment}.yaml"

    with open(config_path, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    data_path = ROOT / config["data"]

    with open(data_path, encoding="utf-8") as file:
        data = yaml.safe_load(file)

    data["path"] = str(
        (data_path.parent / data["path"]).resolve()
    )

    weights = (
        ROOT / "reports" / experiment /
        "weights" / "best.pt"
    )

    model = YOLO(str(weights))

    with tempfile.TemporaryDirectory() as folder:
        temporary_config = Path(folder) / "ppe.yaml"

        with open(temporary_config, "w", encoding="utf-8") as file:
            yaml.safe_dump(data, file)

        metrics = model.val(
            data=str(temporary_config),
            split=split,
            imgsz=config["imgsz"],
            batch=config["batch"],
            device=config["device"],
            workers=config["workers"],
            plots=True,
            project=str(ROOT / "runs" / "ppe"),
            name=f"{experiment}_{split}"
        )

    print("Precision:", metrics.box.mp)
    print("Recall:", metrics.box.mr)
    print("mAP50:", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment",
        choices=["e1", "e2"],
        required=True
    )

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="test"
    )

    args = parser.parse_args()

    evaluate(args.experiment, args.split)