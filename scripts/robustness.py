from pathlib import Path
import shutil

import cv2
import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "data" / "ppe" / "test"
OUTPUT = ROOT / "runs" / "robustness"

CONDITIONS = ["blur", "dark", "low_resolution"]

def modify_image(image, condition):

    if condition == "blur":
        return cv2.GaussianBlur(
            image, (9, 9), 0
        )

    if condition == "dark":
        return (
            image.astype(np.float32) * 0.4
        ).astype(np.uint8)

    if condition == "low_resolution":
        height, width = image.shape[:2]

        small = cv2.resize(
            image,
            (max(1, width // 4),
             max(1, height // 4)),
            interpolation=cv2.INTER_AREA
        )

        return cv2.resize(
            small,
            (width, height),
            interpolation=cv2.INTER_LINEAR
        )

    raise ValueError("Unknown condition")

def prepare_dataset(condition):

    folder = OUTPUT / condition

    images_dir = folder / "images"
    labels_dir = folder / "labels"

    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    for path in sorted((DATASET / "images").glob("*.jpg")):

        image = cv2.imread(str(path))

        if image is None:
            raise ValueError(f"Cannot read image: {path}")

        modified = modify_image(image, condition)

        cv2.imwrite(
            str(images_dir / path.name),
            modified
        )

        label = DATASET / "labels" / (path.stem + ".txt")

        shutil.copy2(label, labels_dir)

    return folder

def create_config(folder):

    with open(
        ROOT / "configs" / "ppe.yaml",
        encoding="utf-8"
    ) as file:
        original = yaml.safe_load(file)

    config = {
        "path": str(folder),
        "train": "images",
        "val": "images",
        "test": "images",
        "nc": 8,
        "names": original["names"]
    }

    config_path = folder / "dataset.yaml"

    with open(config_path, "w", encoding="utf-8") as file:
        yaml.safe_dump(config, file)

    return config_path

def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    if not list((DATASET / "images").glob("*.jpg")):
        raise ValueError("Test images not found")

    weights = ROOT / "reports/e2/weights/best.pt"

    model = YOLO(str(weights))

    results = []

    for condition in ["original"] + CONDITIONS:

        if condition == "original":
            folder = DATASET
            config_dir = OUTPUT / "original"
            config_dir.mkdir(exist_ok=True)

            with open(
                ROOT / "configs/ppe.yaml",
                encoding="utf-8"
            ) as file:
                config = yaml.safe_load(file)

            config["path"] = str(DATASET.parent)

            config_path = config_dir / "dataset.yaml"

            with open(
                config_path, "w", encoding="utf-8"
            ) as file:
                yaml.safe_dump(config, file)

        else:
            folder = prepare_dataset(condition)
            config_path = create_config(folder)

        metrics = model.val(
            data=str(config_path),
            split="test",
            imgsz=416,
            batch=4,
            device="cpu",
            workers=0,
            plots=True,
            project=str(OUTPUT),
            name=f"evaluation_{condition}"
        )

        results.append({
            "condition": condition,
            "precision": metrics.box.mp,
            "recall": metrics.box.mr,
            "mAP50": metrics.box.map50,
            "mAP50-95": metrics.box.map
        })

    table = pd.DataFrame(results)

    table.to_csv(
        OUTPUT / "robustness.csv",
        index=False
    )

    print(table.round(4))


if __name__ == "__main__":
    main()

    