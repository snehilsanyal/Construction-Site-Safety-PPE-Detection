import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]


def predict(experiment, source):
    config_path = ROOT / "configs" / f"{experiment}.yaml"

    with open(config_path, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    weights = (
        ROOT / "reports" / experiment /
        "weights" / "best.pt"
    )

    model = YOLO(str(weights))

    model.predict(
        source=str(source),
        imgsz=config["imgsz"],
        conf=0.25,
        iou=0.7,
        device=config["device"],
        batch=1,
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(ROOT / "runs" / "ppe"),
        name=f"{experiment}_predictions"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment",
        choices=["e1", "e2"],
        default="e2"
    )

    parser.add_argument(
        "--source",
        required=True
    )

    args = parser.parse_args()

    predict(args.experiment, ROOT / args.source)