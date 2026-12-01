import argparse
from pathlib import Path
import tempfile

import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]


def train(config_path):
    with open(config_path, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    model_name = config.pop("model")
    data_path = ROOT / config.pop("data")

    with open(data_path, encoding="utf-8") as file:
        data = yaml.safe_load(file)

    data["path"] = str(
        (data_path.parent / data["path"]).resolve()
    )

    config["project"] = str(ROOT / config["project"])

    with tempfile.TemporaryDirectory() as folder:
        temporary_config = Path(folder) / "ppe.yaml"

        with open(temporary_config, "w", encoding="utf-8") as file:
            yaml.safe_dump(data, file)

        model = YOLO(model_name)

        model.train(
            data=str(temporary_config),
            **config
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True
    )

    args = parser.parse_args()

    train(ROOT / args.config)